<?php

namespace App\Services;

use Illuminate\Http\Client\ConnectionException;
use Illuminate\Http\Client\PendingRequest;
use Illuminate\Http\Client\Response;
use Illuminate\Support\Facades\Http;

/**
 * Client for the lead-scoring API.
 *
 * The CRM never talks to the queue, the models or the scoring database: every action goes
 * through the API, using the API key of the company that is currently selected. The API
 * works out the company from that key, so the CRM can't read another company's leads even
 * by mistake.
 */
class LeadScoreClient
{
    /**
     * @param  array<string, string>  $tenantKeys  company slug => API key
     */
    public function __construct(
        private readonly string $baseUrl,
        private readonly float $timeout,
        private readonly array $tenantKeys,
        private readonly string $adminKey,
    ) {}

    public static function fromConfig(): self
    {
        return new self(
            (string) config('leadscore.api_url'),
            (float) config('leadscore.timeout'),
            (array) config('leadscore.tenant_keys'),
            (string) config('leadscore.admin_key'),
        );
    }

    /**
     * Parse "slug:key,slug:key" (the TENANT_API_KEYS setting shared with the API).
     *
     * @return array<string, string>
     */
    public static function parseTenantKeys(?string $value): array
    {
        $keys = [];
        foreach (explode(',', (string) $value) as $pair) {
            [$slug, $key] = array_pad(explode(':', trim($pair), 2), 2, '');
            if (trim($slug) !== '' && trim($key) !== '') {
                $keys[trim($slug)] = trim($key);
            }
        }

        return $keys;
    }

    /** @return list<string> */
    public function companies(): array
    {
        return array_keys($this->tenantKeys);
    }

    public function hasCompany(string $slug): bool
    {
        return array_key_exists($slug, $this->tenantKeys);
    }

    public function adminEnabled(): bool
    {
        return $this->adminKey !== '';
    }

    // --- Company endpoints ------------------------------------------------------------------

    public function me(string $company): array
    {
        return $this->send(fn () => $this->asCompany($company)->get('/v1/me'));
    }

    public function leads(string $company, ?string $band, int $limit, int $offset): array
    {
        $query = array_filter(
            ['band' => $band, 'limit' => $limit, 'offset' => $offset],
            fn ($value) => $value !== null,
        );

        return $this->send(fn () => $this->asCompany($company)->get('/v1/leads', $query));
    }

    public function lead(string $company, string $externalId): array
    {
        return $this->send(fn () => $this->asCompany($company)->get('/v1/leads/'.rawurlencode($externalId)));
    }

    public function scoreLead(string $company, string $externalId): array
    {
        return $this->send(
            fn () => $this->asCompany($company)->post('/v1/leads/'.rawurlencode($externalId).'/score')
        );
    }

    public function startRescore(string $company): array
    {
        return $this->send(fn () => $this->asCompany($company)->post('/v1/batch-jobs'));
    }

    public function batchJob(string $company, int $id): array
    {
        return $this->send(fn () => $this->asCompany($company)->get("/v1/batch-jobs/{$id}"));
    }

    public function batchJobs(string $company): array
    {
        return $this->send(fn () => $this->asCompany($company)->get('/v1/batch-jobs'));
    }

    public function model(string $company): array
    {
        return $this->send(fn () => $this->asCompany($company)->get('/v1/model'));
    }

    // --- Admin endpoints --------------------------------------------------------------------

    public function tenants(): array
    {
        return $this->send(fn () => $this->asAdmin()->get('/v1/admin/tenants'));
    }

    public function adminAlerts(): array
    {
        return $this->send(fn () => $this->asAdmin()->get('/v1/admin/alerts'));
    }

    public function driftRuns(): array
    {
        return $this->send(fn () => $this->asAdmin()->get('/v1/admin/drift-runs'));
    }

    public function runDriftChecks(): array
    {
        // Evidently reports take a few seconds per company.
        return $this->send(fn () => $this->asAdmin()->timeout(max($this->timeout, 120))->post('/v1/admin/drift-runs'));
    }

    public function promotions(): array
    {
        return $this->send(fn () => $this->asAdmin()->get('/v1/admin/promotions'));
    }

    public function driftReport(int $id): string
    {
        try {
            $response = $this->asAdmin()->accept('text/html')->get("/v1/admin/drift-runs/{$id}/report");
        } catch (ConnectionException) {
            throw ApiException::unreachable();
        }
        if ($response->failed()) {
            throw ApiException::fromResponse($response);
        }

        return $response->body();
    }

    // --- Plumbing ---------------------------------------------------------------------------

    private function base(): PendingRequest
    {
        return Http::baseUrl($this->baseUrl)->timeout($this->timeout)->acceptJson();
    }

    private function asCompany(string $company): PendingRequest
    {
        if (! $this->hasCompany($company)) {
            throw new ApiException("Unknown company \"{$company}\".", 404, 'unknown_company');
        }

        return $this->base()->withHeaders(['X-API-Key' => $this->tenantKeys[$company]]);
    }

    private function asAdmin(): PendingRequest
    {
        if (! $this->adminEnabled()) {
            throw new ApiException('The admin pages are off: ADMIN_API_KEY is not set.', 403, 'admin_disabled');
        }

        return $this->base()->withHeaders(['X-Admin-Key' => $this->adminKey]);
    }

    /**
     * @param  callable(): Response  $call
     */
    private function send(callable $call): array
    {
        try {
            $response = $call();
        } catch (ConnectionException) {
            throw ApiException::unreachable();
        }
        if ($response->failed()) {
            throw ApiException::fromResponse($response);
        }

        return $response->json() ?? [];
    }
}
