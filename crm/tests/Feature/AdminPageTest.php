<?php

namespace Tests\Feature;

use Illuminate\Http\Client\Request;
use Illuminate\Support\Facades\Http;
use Tests\TestCase;

class AdminPageTest extends TestCase
{
    private function driftRun(int $id, string $status, bool $hasReport): array
    {
        return [
            'id' => $id, 'tenant' => 'client-a', 'model' => ['scope' => 'global', 'version' => '3'],
            'status' => $status, 'n_reference' => 2000, 'n_current' => 400, 'drift_share' => $hasReport ? 0.46 : null,
            'drifted_columns' => $hasReport ? ['lead_source', 'total_visits'] : [], 'has_report' => $hasReport,
            'summary' => ['performance' => ['status' => 'skipped', 'labeled_leads' => 0]],
            'created_at' => '2026-12-01T10:00:00Z',
        ];
    }

    public function test_the_monitoring_page_lists_alerts_with_report_links(): void
    {
        Http::fake([
            self::API.'/v1/admin/alerts' => Http::response([[
                'id' => 1, 'tenant' => 'client-a', 'kind' => 'data_drift', 'severity' => 'warning',
                'message' => '46% of the model\'s input columns drifted.', 'details' => null,
                'drift_run_id' => 5, 'created_at' => '2026-12-01T10:00:00Z',
            ]]),
            self::API.'/v1/admin/drift-runs' => Http::response([$this->driftRun(5, 'drift', true), $this->driftRun(4, 'skipped', false)]),
            self::API.'/v1/admin/tenants' => Http::response([$this->company()]),
            self::API.'/v1/admin/promotions' => Http::response([[
                'id' => 2, 'scope' => 'global', 'action' => 'gate', 'accepted' => false, 'challenger_version' => '4',
                'champion_before' => '3', 'champion_after' => '3', 'reasons' => ['Capture@20% did not improve enough.'],
                'metrics' => null, 'note' => null, 'created_at' => '2026-12-01T09:00:00Z',
            ]]),
        ]);

        $this->get('/admin')
            ->assertOk()
            ->assertSee('46% of the model&#039;s input columns drifted.', false)
            ->assertSee('/admin/drift-runs/5/report')
            ->assertDontSee('/admin/drift-runs/4/report')
            ->assertSee('Capture@20% did not improve enough.')
            ->assertSee('rejected');

        Http::assertSent(fn (Request $r) => $r->hasHeader('X-Admin-Key', 'test-admin-key'));
        Http::assertNotSent(fn (Request $r) => $r->hasHeader('X-API-Key'));
    }

    public function test_the_drift_report_is_passed_through(): void
    {
        Http::fake([
            self::API.'/v1/admin/drift-runs/5/report' => Http::response('<html><body>Evidently report</body></html>', 200, ['Content-Type' => 'text/html']),
        ]);

        $this->get('/admin/drift-runs/5/report')
            ->assertOk()
            ->assertHeader('Content-Type', 'text/html; charset=UTF-8')
            ->assertSee('Evidently report');
    }

    public function test_run_checks_reports_how_many_companies_drifted(): void
    {
        Http::fake([
            self::API.'/v1/admin/drift-runs' => Http::response([$this->driftRun(6, 'drift', true), $this->driftRun(7, 'ok', true)]),
        ]);

        $this->post('/admin/checks')
            ->assertRedirect('/admin')
            ->assertSessionHas('status', 'Checked 2 companies: 1 with drift.');
    }

    public function test_the_admin_pages_are_off_without_an_admin_key(): void
    {
        config(['leadscore.admin_key' => '']);
        Http::fake();

        $this->get('/admin')->assertForbidden()->assertSee('ADMIN_API_KEY is not set');
        Http::assertNothingSent();
    }
}
