<?php

namespace Tests\Feature;

use Illuminate\Http\Client\Request;
use Illuminate\Support\Facades\Http;
use Tests\TestCase;

class CompanySwitchTest extends TestCase
{
    public function test_switching_company_changes_the_api_key_that_is_sent(): void
    {
        Http::fake([
            self::API.'/v1/me' => Http::response($this->company('client-b')),
            self::API.'/v1/model' => Http::response($this->model()),
            self::API.'/v1/batch-jobs' => Http::response([]),
            self::API.'/v1/leads*' => Http::response([
                'total' => 0, 'limit' => 25, 'offset' => 0,
                'band_counts' => ['hot' => 0, 'warm' => 0, 'cold' => 0, 'unscored' => 0], 'items' => [],
            ]),
        ]);

        $this->post('/company', ['company' => 'client-b'])
            ->assertRedirect('/')
            ->assertSessionHas('company', 'client-b');

        $this->get('/')->assertOk()->assertSee('Simulated company B');

        Http::assertSent(fn (Request $r) => $r->hasHeader('X-API-Key', 'test-key-b'));
        Http::assertNotSent(fn (Request $r) => $r->hasHeader('X-API-Key', 'test-key-a'));
    }

    public function test_an_unknown_company_is_rejected(): void
    {
        Http::fake();

        $this->from('/')
            ->post('/company', ['company' => 'client-z'])
            ->assertRedirect('/')
            ->assertSessionHasErrors('company');

        $this->assertNull(session('company'));
        Http::assertNothingSent();
    }

    public function test_the_tenant_comes_only_from_the_key(): void
    {
        // Even with a company in the URL or form, requests carry only the selected company's key.
        Http::fake([
            self::API.'/v1/leads/L-1/score' => Http::response([
                'probability' => 0.2, 'band' => 'cold', 'reasons' => [], 'latency_ms' => 1.0,
                'model' => ['scope' => 'global', 'version' => '3'], 'external_id' => 'L-1',
            ]),
        ]);

        $this->withSession(['company' => 'client-a'])
            ->post('/leads/L-1/score?company=client-b', ['company' => 'client-b'])
            ->assertRedirect('/leads/L-1');

        Http::assertSent(fn (Request $r) => $r->hasHeader('X-API-Key', 'test-key-a')
            && ! str_contains($r->url(), 'client-b') && ! str_contains($r->body(), 'client-b'));
    }
}
