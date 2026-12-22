<?php

namespace App\Http\Controllers;

use App\Services\LeadScoreClient;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\View\View;

class LeadController extends Controller
{
    private const PER_PAGE = 25;

    private const BANDS = ['hot', 'warm', 'cold'];

    public function index(Request $request, LeadScoreClient $api): View
    {
        $company = $this->company($request, $api);
        $band = in_array($request->query('band'), self::BANDS, true) ? $request->query('band') : null;
        $page = max(1, (int) $request->query('page', 1));

        $leads = $api->leads($company, $band, self::PER_PAGE, ($page - 1) * self::PER_PAGE);
        $jobs = $api->batchJobs($company);

        return view('leads.index', [
            'company' => $api->me($company),
            'model' => $api->model($company),
            'leads' => $leads['items'],
            'total' => $leads['total'],
            'bandCounts' => $leads['band_counts'],
            'band' => $band,
            'page' => $page,
            'pages' => max(1, (int) ceil($leads['total'] / self::PER_PAGE)),
            'latestJob' => $jobs[0] ?? null,
        ]);
    }

    public function show(Request $request, LeadScoreClient $api, string $lead): View
    {
        $company = $this->company($request, $api);

        return view('leads.show', [
            'company' => $api->me($company),
            'lead' => $api->lead($company, $lead),
        ]);
    }

    public function score(Request $request, LeadScoreClient $api, string $lead): RedirectResponse
    {
        $company = $this->company($request, $api);
        $result = $api->scoreLead($company, $lead);

        return redirect()
            ->route('leads.show', $lead)
            ->with('status', sprintf(
                'Scored just now: %s%% (%s), model %s v%s.',
                number_format($result['probability'] * 100, 1),
                $result['band'],
                $result['model']['scope'],
                $result['model']['version'],
            ));
    }
}
