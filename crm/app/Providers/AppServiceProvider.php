<?php

namespace App\Providers;

use App\Services\LeadScoreClient;
use Illuminate\Support\Facades\View;
use Illuminate\Support\ServiceProvider;

class AppServiceProvider extends ServiceProvider
{
    public function register(): void
    {
        $this->app->singleton(LeadScoreClient::class, fn () => LeadScoreClient::fromConfig());
    }

    public function boot(): void
    {
        // Every page shows the company switcher.
        View::composer('layouts.app', function ($view) {
            $api = $this->app->make(LeadScoreClient::class);
            $view->with('companies', $api->companies());
            $view->with('currentCompany', session('company'));
            $view->with('adminEnabled', $api->adminEnabled());
        });
    }
}
