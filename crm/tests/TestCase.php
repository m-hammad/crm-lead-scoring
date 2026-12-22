<?php

namespace Tests;

use Illuminate\Foundation\Testing\TestCase as BaseTestCase;
use Illuminate\Support\Facades\Http;

abstract class TestCase extends BaseTestCase
{
    protected const API = 'http://scoring-api.test';

    protected function setUp(): void
    {
        parent::setUp();

        // A fresh random key per test run; no key is stored in the repository.
        config(['app.key' => 'base64:'.base64_encode(random_bytes(32))]);
        config([
            'leadscore.api_url' => self::API,
            'leadscore.tenant_keys' => ['client-a' => 'test-key-a', 'client-b' => 'test-key-b'],
            'leadscore.admin_key' => 'test-admin-key',
        ]);

        // No test may reach a real server.
        Http::preventStrayRequests();
    }

    protected function lead(string $id, ?float $score, ?string $band, array $overrides = []): array
    {
        return array_merge([
            'external_id' => $id,
            'display_name' => "Lead {$id}",
            'attributes' => ['lead_source' => 'Google', 'total_visits' => 4.0],
            'converted' => null,
            'latest_score' => $score,
            'latest_band' => $band,
            'latest_model' => $score === null ? null : 'global:3',
            'scored_at' => $score === null ? null : '2026-12-01T10:00:00Z',
            'created_at' => '2026-11-20T09:00:00Z',
        ], $overrides);
    }

    protected function company(string $slug = 'client-a'): array
    {
        return [
            'slug' => $slug,
            'name' => 'Simulated company '.strtoupper(substr($slug, -1)),
            'model_scope' => 'global',
            'model_decision' => ['scope' => 'global', 'reason' => 'Its own model did not beat the global model.'],
        ];
    }

    protected function model(): array
    {
        return [
            'scope' => 'global', 'version' => '3', 'kind' => 'lightgbm', 'trained_at' => '2026-12-01T00:00:00Z',
            'data_source' => 'synthetic', 'calibrated' => true, 'band_thresholds' => ['hot' => 0.62, 'warm' => 0.31],
            'features' => ['lead_source'], 'test_metrics' => null, 'served_because' => null,
        ];
    }

    protected function job(int $id, string $status, int $processed = 0, int $total = 100): array
    {
        return [
            'id' => $id, 'status' => $status, 'total' => $total, 'processed' => $processed,
            'progress' => $total ? $processed / $total : 0.0, 'failed_leads' => 0,
            'chunks_total' => 2, 'chunks_done' => $processed === $total ? 2 : 0, 'chunks_failed' => 0,
            'retries' => 0, 'runs' => 1, 'model' => ['scope' => 'global', 'version' => '3'], 'error' => null,
            'created_at' => '2026-12-01T10:00:00Z', 'started_at' => null, 'finished_at' => null,
        ];
    }
}
