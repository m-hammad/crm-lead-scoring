@extends('layouts.app')

@section('title', 'Rescore job #'.$job['id'])

@php($active = in_array($job['status'], ['queued', 'running'], true))

@push('head')
    @if ($active)
        {{-- Without JavaScript the page reloads itself; with it, the script below updates in place. --}}
        <noscript><meta http-equiv="refresh" content="3"></noscript>
    @endif
@endpush

@section('content')
    <p><a href="{{ route('leads.index') }}">← All leads</a></p>

    <h1>Rescoring all leads</h1>
    <p class="muted">{{ $company['name'] }} · job #{{ $job['id'] }}. The scoring worker processes the
        leads in chunks; a chunk that fails is retried without failing the whole job.</p>

    <section class="card" id="job" data-progress-url="{{ route('jobs.progress', $job['id']) }}"
             data-active="{{ $active ? '1' : '0' }}">
        <div class="progress-line">
            <span class="status status-{{ $job['status'] }}" data-field="status">{{ str_replace('_', ' ', $job['status']) }}</span>
            <span data-field="counts">{{ number_format($job['processed']) }} of {{ number_format($job['total']) }} leads</span>
        </div>
        <div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax="100"
             aria-valuenow="{{ round($job['progress'] * 100) }}">
            <div class="progress-bar" data-field="bar" style="width: {{ round($job['progress'] * 100) }}%"></div>
        </div>

        <dl class="details compact">
            <dt>Chunks</dt>
            <dd data-field="chunks">{{ $job['chunks_done'] }} of {{ $job['chunks_total'] }} done, {{ $job['chunks_failed'] }} failed</dd>
            <dt>Retries</dt>
            <dd data-field="retries">{{ $job['retries'] }}</dd>
            <dt>Leads that could not be scored</dt>
            <dd data-field="failed">{{ $job['failed_leads'] }}</dd>
            <dt>Model</dt>
            <dd data-field="model">{{ $job['model'] ? $job['model']['scope'].' v'.$job['model']['version'] : 'chosen when the job starts' }}</dd>
            <dt>Started</dt>
            <dd data-field="started">{{ $job['started_at'] ? \Illuminate\Support\Carbon::parse($job['started_at'])->utc()->format('M j, Y, g:i:s A').' UTC' : 'waiting for a worker' }}</dd>
        </dl>
        <p class="flash flash-error" data-field="error" @if (! $job['error']) hidden @endif>{{ $job['error'] }}</p>
        <p data-field="done" @if ($active) hidden @endif><a class="btn" href="{{ route('leads.index') }}">See the rescored leads</a></p>
    </section>

    <script>
        (function () {
            const box = document.getElementById('job');
            if (box.dataset.active !== '1') return;
            const field = (name) => box.querySelector('[data-field="' + name + '"]');
            const number = (n) => n.toLocaleString('en-US');
            // Same format as the server-side rendering above, e.g. "Dec 17, 2026, 1:35:07 AM UTC".
            const time = (iso) => new Date(iso).toLocaleString('en-US', {
                month: 'short', day: 'numeric', year: 'numeric',
                hour: 'numeric', minute: '2-digit', second: '2-digit', timeZone: 'UTC',
            }) + ' UTC';
            async function poll() {
                try {
                    const response = await fetch(box.dataset.progressUrl, {headers: {'Accept': 'application/json'}});
                    if (!response.ok) throw new Error('HTTP ' + response.status);
                    const job = await response.json();
                    const status = field('status');
                    status.textContent = job.status.replaceAll('_', ' ');
                    status.className = 'status status-' + job.status;
                    field('counts').textContent = number(job.processed) + ' of ' + number(job.total) + ' leads';
                    field('bar').style.width = Math.round(job.progress * 100) + '%';
                    field('bar').parentElement.setAttribute('aria-valuenow', Math.round(job.progress * 100));
                    field('chunks').textContent = job.chunks_done + ' of ' + job.chunks_total + ' done, ' + job.chunks_failed + ' failed';
                    field('retries').textContent = job.retries;
                    field('failed').textContent = job.failed_leads;
                    if (job.model) field('model').textContent = job.model.scope + ' v' + job.model.version;
                    if (job.started_at) field('started').textContent = time(job.started_at);
                    if (job.error) { field('error').textContent = job.error; field('error').hidden = false; }
                    if (job.status === 'queued' || job.status === 'running') {
                        setTimeout(poll, 1000);
                    } else {
                        field('done').hidden = false;
                    }
                } catch (e) {
                    setTimeout(poll, 3000);
                }
            }
            setTimeout(poll, 1000);
        })();
    </script>
@endsection
