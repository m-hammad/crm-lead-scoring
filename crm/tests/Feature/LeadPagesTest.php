<?php

namespace Tests\Feature;

use Illuminate\Http\Client\Request;
use Illuminate\Support\Facades\Http;
use Tests\TestCase;

class LeadPagesTest extends TestCase
{
    private function fakeLeadList(): void
    {
        Http::fake([
            self::API.'/v1/me' => Http::response($this->company()),
            self::API.'/v1/model' => Http::response($this->model()),
            self::API.'/v1/batch-jobs' => Http::response([]),
            self::API.'/v1/leads*' => Http::response([
                'total' => 3, 'limit' => 25, 'offset' => 0,
                'band_counts' => ['hot' => 1, 'warm' => 1, 'cold' => 0, 'unscored' => 1],
                'items' => [
                    $this->lead('L-1', 0.81, 'hot'),
                    $this->lead('L-2', 0.44, 'warm', ['converted' => 1]),
                    $this->lead('L-3', null, null),
                ],
            ]),
        ]);
    }

    public function test_the_lead_list_shows_leads_in_the_api_order_with_their_bands(): void
    {
        $this->fakeLeadList();

        $this->get('/')
            ->assertOk()
            ->assertSeeInOrder(['Lead L-1', '81.0%', 'Hot', 'Lead L-2', '44.0%', 'Warm', 'Converted', 'Lead L-3', 'Not scored'])
            ->assertSee('Rescore all leads')
            ->assertSee('1 not scored yet');

        // The first company is selected by default, and its key is the one sent.
        // (The fake records the query as the array the client passed, so the numbers are ints.)
        Http::assertSent(fn (Request $r) => str_starts_with($r->url(), self::API.'/v1/leads')
            && $r->hasHeader('X-API-Key', 'test-key-a')
            && $r['limit'] === 25 && $r['offset'] === 0);
    }

    public function test_the_band_filter_and_page_are_passed_to_the_api(): void
    {
        $this->fakeLeadList();

        $this->get('/?band=hot&page=3')->assertOk();
        Http::assertSent(fn (Request $r) => str_starts_with($r->url(), self::API.'/v1/leads')
            && $r['band'] === 'hot' && $r['offset'] === 50);
    }

    public function test_an_unknown_band_is_ignored(): void
    {
        $this->fakeLeadList();

        $this->get('/?band=lukewarm')->assertOk();
        Http::assertNotSent(fn (Request $r) => str_contains($r->url(), 'band='));
    }

    public function test_the_lead_page_shows_the_score_and_the_three_reasons(): void
    {
        Http::fake([
            self::API.'/v1/me' => Http::response($this->company()),
            self::API.'/v1/leads/L-1' => Http::response($this->lead('L-1', 0.81, 'hot') + [
                'latest_prediction' => [
                    'probability' => 0.81, 'band' => 'hot', 'latency_ms' => 4.2, 'created_at' => '2026-12-01T10:00:00Z',
                    'model' => ['scope' => 'global', 'version' => '3'],
                    'reasons' => [
                        ['feature' => 'website', 'label' => 'Website', 'value' => 1200, 'direction' => 'raises', 'contribution' => 0.9, 'text' => 'Spent a lot of time on the website, which raises the score'],
                        ['feature' => 'lead_origin', 'label' => 'Lead origin', 'value' => 'API', 'direction' => 'lowers', 'contribution' => -0.3, 'text' => 'Came in through “API”, which lowers the score'],
                        ['feature' => 'do_not_email', 'label' => 'Email opt-out', 'value' => 'No', 'direction' => 'raises', 'contribution' => 0.1, 'text' => 'Did not opt out of email, which raises the score'],
                    ],
                ],
            ]),
        ]);

        $this->get('/leads/L-1')
            ->assertOk()
            ->assertSee('81.0%')
            ->assertSee('Score this lead')
            ->assertSeeInOrder([
                'Spent a lot of time on the website, which raises the score',
                'Came in through “API”, which lowers the score',
                'Did not opt out of email, which raises the score',
            ], false)
            ->assertSee('Lead source')
            ->assertSee('Google');
    }

    public function test_score_this_lead_calls_the_api_and_reports_the_model_version(): void
    {
        Http::fake([
            self::API.'/v1/leads/L-1/score' => Http::response([
                'probability' => 0.5, 'band' => 'warm', 'reasons' => [], 'latency_ms' => 3.0,
                'model' => ['scope' => 'client-a', 'version' => '2'], 'external_id' => 'L-1',
            ]),
        ]);

        $this->post('/leads/L-1/score')
            ->assertRedirect('/leads/L-1')
            ->assertSessionHas('status', 'Scored just now: 50.0% (warm), model client-a v2.');

        Http::assertSent(fn (Request $r) => $r->method() === 'POST'
            && $r->url() === self::API.'/v1/leads/L-1/score'
            && $r->hasHeader('X-API-Key', 'test-key-a'));
    }

    public function test_a_lead_of_another_company_shows_not_found(): void
    {
        Http::fake([
            self::API.'/v1/me' => Http::response($this->company()),
            self::API.'/v1/leads/*' => Http::response(
                ['error' => 'lead_not_found', 'message' => 'No lead with this ID exists for your company.'], 404
            ),
        ]);

        $this->get('/leads/B-7')
            ->assertNotFound()
            ->assertSee('No lead with this ID exists for your company.');
    }

    public function test_an_unreachable_api_gives_a_readable_error(): void
    {
        Http::fake(fn () => Http::failedConnection());

        $this->get('/')
            ->assertServiceUnavailable()
            ->assertSee('The scoring API is not reachable right now.');
    }
}
