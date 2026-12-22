<?php

namespace Tests\Feature;

use Illuminate\Http\Client\Request;
use Illuminate\Support\Facades\Http;
use Tests\TestCase;

class RescoreTest extends TestCase
{
    public function test_rescore_all_starts_a_batch_job_through_the_api(): void
    {
        Http::fake([
            self::API.'/v1/batch-jobs' => Http::response($this->job(12, 'queued'), 202),
        ]);

        $this->post('/rescore')->assertRedirect('/jobs/12');

        Http::assertSent(fn (Request $r) => $r->method() === 'POST'
            && $r->url() === self::API.'/v1/batch-jobs'
            && $r->hasHeader('X-API-Key', 'test-key-a'));
    }

    public function test_the_job_page_shows_progress_and_polls_while_running(): void
    {
        Http::fake([
            self::API.'/v1/me' => Http::response($this->company()),
            self::API.'/v1/batch-jobs/12' => Http::response($this->job(12, 'running', 40, 100)),
        ]);

        $this->get('/jobs/12')
            ->assertOk()
            ->assertSee('running')
            ->assertSee('40 of 100 leads')
            ->assertSee('width: 40%', false)
            ->assertSee('data-active="1"', false)
            ->assertSee('http-equiv="refresh"', false);
    }

    public function test_a_finished_job_does_not_poll(): void
    {
        Http::fake([
            self::API.'/v1/me' => Http::response($this->company()),
            self::API.'/v1/batch-jobs/12' => Http::response(
                ['started_at' => '2026-12-01T10:00:05+00:00'] + $this->job(12, 'succeeded', 100, 100)
            ),
        ]);

        $this->get('/jobs/12')
            ->assertOk()
            ->assertSee('data-active="0"', false)
            ->assertDontSee('http-equiv="refresh"', false)
            ->assertSee('See the rescored leads')
            ->assertSee('Dec 1, 2026, 10:00:05 AM UTC');
    }

    public function test_a_queued_job_has_not_started_yet(): void
    {
        Http::fake([
            self::API.'/v1/me' => Http::response($this->company()),
            self::API.'/v1/batch-jobs/12' => Http::response($this->job(12, 'queued')),
        ]);

        $this->get('/jobs/12')
            ->assertOk()
            ->assertSee('<dd data-field="started">waiting for a worker</dd>', false);
    }

    public function test_the_progress_endpoint_returns_the_api_job_as_json(): void
    {
        Http::fake([
            self::API.'/v1/batch-jobs/12' => Http::response($this->job(12, 'completed_with_errors', 100, 100)),
        ]);

        $this->getJson('/jobs/12/progress')
            ->assertOk()
            ->assertJson(['id' => 12, 'status' => 'completed_with_errors', 'processed' => 100]);
    }

    public function test_a_job_of_another_company_is_not_found(): void
    {
        Http::fake([
            self::API.'/v1/batch-jobs/99' => Http::response(
                ['error' => 'job_not_found', 'message' => 'No batch job with this ID exists for your company.'], 404
            ),
        ]);

        $this->getJson('/jobs/99/progress')
            ->assertNotFound()
            ->assertJson(['error' => 'job_not_found']);
    }
}
