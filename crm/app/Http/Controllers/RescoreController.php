<?php

namespace App\Http\Controllers;

use App\Services\LeadScoreClient;
use Illuminate\Http\JsonResponse;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\View\View;

class RescoreController extends Controller
{
    /**
     * "Rescore all leads": asks the API to start a batch job. The API queues it for the
     * worker; the CRM never talks to the queue itself.
     */
    public function store(Request $request, LeadScoreClient $api): RedirectResponse
    {
        $job = $api->startRescore($this->company($request, $api));

        return redirect()->route('jobs.show', $job['id']);
    }

    public function show(Request $request, LeadScoreClient $api, int $job): View
    {
        $company = $this->company($request, $api);

        return view('jobs.show', [
            'company' => $api->me($company),
            'job' => $api->batchJob($company, $job),
        ]);
    }

    /** Progress for the page's polling script. */
    public function progress(Request $request, LeadScoreClient $api, int $job): JsonResponse
    {
        return response()->json($api->batchJob($this->company($request, $api), $job));
    }
}
