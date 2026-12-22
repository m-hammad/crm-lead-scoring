<?php

namespace App\Http\Controllers;

use App\Services\ApiException;
use App\Services\LeadScoreClient;
use Illuminate\Http\Request;

abstract class Controller
{
    /**
     * The company whose data is shown: the one picked in the switcher, or the first one.
     */
    protected function company(Request $request, LeadScoreClient $api): string
    {
        $company = $request->session()->get('company');
        if (! is_string($company) || ! $api->hasCompany($company)) {
            $company = $api->companies()[0]
                ?? throw new ApiException(
                    'No companies are configured. Set TENANT_API_KEYS (see .env.example).',
                    500,
                    'no_companies',
                );
            $request->session()->put('company', $company);
        }

        return $company;
    }
}
