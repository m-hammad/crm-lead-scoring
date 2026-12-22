@extends('layouts.app')

@section('title', 'Monitoring')

@section('content')
    <div class="page-head">
        <div>
            <h1>Monitoring</h1>
            <p class="muted">Drift and performance checks for every company, which model serves each one,
                and the history of model promotions. The scheduler runs the checks every hour.
                Demo page: there is no login.</p>
        </div>
        <form method="POST" action="{{ route('admin.checks') }}">
            @csrf
            <button type="submit" class="btn btn-primary">Run checks now</button>
        </form>
    </div>

    <section class="card">
        <h2>Alerts</h2>
        @if (count($alerts) === 0)
            <p class="empty">No alerts. Drift or a drop in capture@20% would show up here.</p>
        @else
            <table class="table">
                <thead><tr><th>When</th><th>Company</th><th>Type</th><th>Message</th><th></th></tr></thead>
                <tbody>
                @foreach ($alerts as $alert)
                    <tr>
                        <td class="nowrap">{{ \Illuminate\Support\Carbon::parse($alert['created_at'])->toDayDateTimeString() }}</td>
                        <td>{{ $alert['tenant'] ?? '–' }}</td>
                        <td><span class="severity severity-{{ $alert['severity'] }}">{{ $alert['kind'] === 'performance' ? 'Performance' : 'Data drift' }}</span></td>
                        <td>{{ $alert['message'] }}</td>
                        <td class="nowrap">
                            @if ($alert['drift_run_id'] && isset($reportRuns[$alert['drift_run_id']]))
                                <a href="{{ route('admin.report', $alert['drift_run_id']) }}" target="_blank" rel="noopener">Drift report</a>
                            @endif
                        </td>
                    </tr>
                @endforeach
                </tbody>
            </table>
        @endif
    </section>

    <section class="card">
        <h2>Which model serves each company</h2>
        <table class="table">
            <thead><tr><th>Company</th><th>Model</th><th>Why</th></tr></thead>
            <tbody>
            @foreach ($tenants as $tenant)
                <tr>
                    <td>{{ $tenant['name'] }} <div class="sub">{{ $tenant['slug'] }}</div></td>
                    <td class="mono">{{ $tenant['model_scope'] }}</td>
                    <td>{{ $tenant['model_decision']['reason'] ?? 'Not decided yet.' }}</td>
                </tr>
            @endforeach
            </tbody>
        </table>
    </section>

    <section class="card">
        <h2>Drift checks</h2>
        @if (count($driftRuns) === 0)
            <p class="empty">No checks have run yet. Use “Run checks now”.</p>
        @else
            <table class="table">
                <thead>
                <tr><th>When</th><th>Company</th><th>Model</th><th>Result</th><th class="num">Drifted columns</th>
                    <th class="num">Leads (reference / recent)</th><th>Capture@20%</th><th></th></tr>
                </thead>
                <tbody>
                @foreach ($driftRuns as $run)
                    @php($performance = $run['summary']['performance'] ?? null)
                    <tr>
                        <td class="nowrap">{{ \Illuminate\Support\Carbon::parse($run['created_at'])->toDayDateTimeString() }}</td>
                        <td>{{ $run['tenant'] }}</td>
                        <td class="mono">{{ $run['model']['scope'] }} v{{ $run['model']['version'] }}</td>
                        <td>
                            <span class="status status-{{ $run['status'] }}">{{ $run['status'] }}</span>
                            @if ($run['status'] === 'skipped' && isset($run['summary']['reason']))
                                <div class="sub">{{ $run['summary']['reason'] }}</div>
                            @endif
                        </td>
                        <td class="num">
                            @if ($run['drift_share'] !== null)
                                {{ number_format($run['drift_share'] * 100, 0) }}%
                                @if (count($run['drifted_columns']) > 0)
                                    <div class="sub">{{ implode(', ', $run['drifted_columns']) }}</div>
                                @endif
                            @else
                                –
                            @endif
                        </td>
                        <td class="num">{{ number_format($run['n_reference']) }} / {{ number_format($run['n_current']) }}</td>
                        <td>
                            @if ($performance && $performance['status'] !== 'skipped')
                                <span class="status status-{{ $performance['status'] }}">{{ number_format($performance['capture_at_20'] * 100, 1) }}%</span>
                                <div class="sub">test set {{ number_format(($performance['reference_capture_at_20'] ?? 0) * 100, 1) }}%, {{ $performance['labeled_leads'] }} new outcomes</div>
                            @else
                                <span class="muted">not enough new outcomes</span>
                            @endif
                        </td>
                        <td class="nowrap">
                            @if ($run['has_report'])
                                <a href="{{ route('admin.report', $run['id']) }}" target="_blank" rel="noopener">Report</a>
                            @endif
                        </td>
                    </tr>
                @endforeach
                </tbody>
            </table>
        @endif
    </section>

    <section class="card">
        <h2>Promotion history</h2>
        @if (count($promotions) === 0)
            <p class="empty">No promotions yet.</p>
        @else
            <table class="table">
                <thead><tr><th>When</th><th>Model</th><th>Action</th><th>Result</th><th>Champion</th><th>Why</th></tr></thead>
                <tbody>
                @foreach ($promotions as $promotion)
                    <tr>
                        <td class="nowrap">{{ \Illuminate\Support\Carbon::parse($promotion['created_at'])->toDayDateTimeString() }}</td>
                        <td class="mono">{{ $promotion['scope'] }}</td>
                        <td>{{ $promotion['action'] }}</td>
                        <td>
                            <span class="status {{ $promotion['accepted'] ? 'status-ok' : 'status-rejected' }}">{{ $promotion['accepted'] ? 'accepted' : 'rejected' }}</span>
                            @if ($promotion['challenger_version'])
                                <div class="sub">challenger v{{ $promotion['challenger_version'] }}</div>
                            @endif
                        </td>
                        <td class="nowrap">v{{ $promotion['champion_before'] ?? '–' }} → v{{ $promotion['champion_after'] ?? '–' }}</td>
                        <td>
                            @foreach ($promotion['reasons'] as $reason)
                                <div>{{ $reason }}</div>
                            @endforeach
                            @if ($promotion['note'])
                                <div class="sub">{{ $promotion['note'] }}</div>
                            @endif
                        </td>
                    </tr>
                @endforeach
                </tbody>
            </table>
        @endif
    </section>
@endsection
