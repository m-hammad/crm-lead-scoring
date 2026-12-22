<?php

use App\Services\LeadScoreClient;

return [
    // Where the scoring API runs (inside Docker Compose: http://api:8000).
    'api_url' => rtrim((string) env('LEADSCORE_API_URL', 'http://localhost:8000'), '/'),

    'timeout' => (float) env('LEADSCORE_API_TIMEOUT', 15),

    // The simulated companies and their API keys, from the same TENANT_API_KEYS setting the
    // API uses. A real CRM would hold one key per installation; this demo holds all of them
    // so you can switch between companies.
    'tenant_keys' => LeadScoreClient::parseTenantKeys(env('TENANT_API_KEYS')),

    // Used only by the admin page (alerts, drift reports, promotion history).
    'admin_key' => (string) env('ADMIN_API_KEY', ''),
];
