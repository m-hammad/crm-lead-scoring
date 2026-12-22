<?php

namespace App\Http\Controllers;

use App\Services\LeadScoreClient;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Validation\Rule;

class CompanyController extends Controller
{
    /**
     * The "current company" switcher. Only the API key changes: the API decides which leads
     * that key may see.
     */
    public function switch(Request $request, LeadScoreClient $api): RedirectResponse
    {
        $validated = $request->validate([
            'company' => ['required', 'string', Rule::in($api->companies())],
        ]);
        $request->session()->put('company', $validated['company']);

        return redirect()->route('leads.index');
    }
}
