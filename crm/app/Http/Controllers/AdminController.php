<?php

namespace App\Http\Controllers;

use App\Services\LeadScoreClient;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Response;
use Illuminate\View\View;

/**
 * Monitoring overview: alerts, drift checks (with Evidently reports), which model serves each
 * company, and the promotion history. Demo only: there is no login (out of scope).
 */
class AdminController extends Controller
{
    public function index(LeadScoreClient $api): View
    {
        $driftRuns = $api->driftRuns();

        return view('admin.index', [
            'alerts' => $api->adminAlerts(),
            'driftRuns' => $driftRuns,
            // Drift runs that have an Evidently report (skipped runs don't), for the alert links.
            'reportRuns' => array_column(array_filter($driftRuns, fn ($run) => $run['has_report']), 'id', 'id'),
            'tenants' => $api->tenants(),
            'promotions' => $api->promotions(),
        ]);
    }

    public function runChecks(LeadScoreClient $api): RedirectResponse
    {
        $runs = $api->runDriftChecks();
        $drifted = count(array_filter($runs, fn ($run) => $run['status'] === 'drift'));

        return redirect()->route('admin.index')->with(
            'status',
            sprintf('Checked %d companies: %d with drift.', count($runs), $drifted),
        );
    }

    public function report(LeadScoreClient $api, int $run): Response
    {
        return response($api->driftReport($run), 200, [
            'Content-Type' => 'text/html; charset=UTF-8',
            // The report is a self-contained Evidently page: don't let it be framed elsewhere.
            'X-Frame-Options' => 'SAMEORIGIN',
        ]);
    }
}
