<?php

namespace Tests\Unit;

use App\Services\LeadScoreClient;
use PHPUnit\Framework\TestCase;

class LeadScoreClientTest extends TestCase
{
    public function test_tenant_keys_are_parsed_from_the_shared_setting(): void
    {
        $this->assertSame(
            ['client-a' => 'k1', 'client-b' => 'k:2'],
            LeadScoreClient::parseTenantKeys(' client-a:k1 , client-b:k:2,broken,:nokey,noslug:'),
        );
    }

    public function test_an_empty_setting_means_no_companies(): void
    {
        $this->assertSame([], LeadScoreClient::parseTenantKeys(null));
        $this->assertSame([], LeadScoreClient::parseTenantKeys(''));
    }
}
