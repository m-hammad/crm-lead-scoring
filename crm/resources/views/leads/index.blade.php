@extends('layouts.app')

@section('title', 'Leads')

@section('content')
    <div class="page-head">
        <div>
            <h1>{{ $company['name'] }}</h1>
            <p class="muted">
                Leads sorted by their chance of converting. Scored by the
                <strong>{{ $model['scope'] === 'global' ? 'global' : 'company' }} model</strong>,
                version {{ $model['version'] }} ({{ $model['kind'] === 'lightgbm' ? 'LightGBM' : 'logistic regression' }}).
                @if ($model['served_because'])
                    <span class="why">{{ $model['served_because'] }}</span>
                @endif
            </p>
        </div>
        <form method="POST" action="{{ route('rescore.store') }}">
            @csrf
            <button type="submit" class="btn btn-primary">Rescore all leads</button>
        </form>
    </div>

    @if ($latestJob)
        <p class="job-line">
            Last rescore: <a href="{{ route('jobs.show', $latestJob['id']) }}">job #{{ $latestJob['id'] }}</a>,
            <span class="status status-{{ $latestJob['status'] }}">{{ str_replace('_', ' ', $latestJob['status']) }}</span>
            ({{ number_format($latestJob['processed']) }} of {{ number_format($latestJob['total']) }} leads).
        </p>
    @endif

    <nav class="tabs" aria-label="Filter by band">
        <a href="{{ route('leads.index') }}" @class(['active' => $band === null])>
            All <span class="count">{{ number_format(array_sum($bandCounts)) }}</span>
        </a>
        @foreach (['hot', 'warm', 'cold'] as $b)
            <a href="{{ route('leads.index', ['band' => $b]) }}" @class(['active' => $band === $b])>
                <span class="dot dot-{{ $b }}"></span>{{ ucfirst($b) }}
                <span class="count">{{ number_format($bandCounts[$b] ?? 0) }}</span>
            </a>
        @endforeach
        @if (($bandCounts['unscored'] ?? 0) > 0)
            <span class="tab-note">{{ number_format($bandCounts['unscored']) }} not scored yet</span>
        @endif
    </nav>

    @if (count($leads) === 0)
        <p class="empty">No leads here yet.</p>
    @else
        <table class="table">
            <thead>
            <tr>
                <th>Lead</th>
                <th class="num">Chance to convert</th>
                <th>Band</th>
                <th>Source</th>
                <th>Model</th>
                <th>Scored</th>
                <th>Outcome</th>
            </tr>
            </thead>
            <tbody>
            @foreach ($leads as $lead)
                <tr>
                    <td>
                        <a href="{{ route('leads.show', $lead['external_id']) }}">{{ $lead['display_name'] ?: $lead['external_id'] }}</a>
                        <div class="sub">{{ $lead['external_id'] }}</div>
                    </td>
                    <td class="num">
                        @if ($lead['latest_score'] !== null)
                            {{ number_format($lead['latest_score'] * 100, 1) }}%
                        @else
                            <span class="muted">–</span>
                        @endif
                    </td>
                    <td>@include('partials.band', ['band' => $lead['latest_band']])</td>
                    <td>{{ $lead['attributes']['lead_source'] ?? '–' }}</td>
                    <td class="mono">{{ $lead['latest_model'] ?? '–' }}</td>
                    <td>{{ $lead['scored_at'] ? \Illuminate\Support\Carbon::parse($lead['scored_at'])->diffForHumans() : '–' }}</td>
                    <td>
                        @if ($lead['converted'] === 1)
                            <span class="outcome outcome-won">Converted</span>
                        @elseif ($lead['converted'] === 0)
                            <span class="outcome">Not converted</span>
                        @else
                            <span class="muted">Open</span>
                        @endif
                    </td>
                </tr>
            @endforeach
            </tbody>
        </table>

        <nav class="pager" aria-label="Pages">
            @if ($page > 1)
                <a class="btn btn-small" href="{{ route('leads.index', array_filter(['band' => $band, 'page' => $page - 1])) }}">← Previous</a>
            @endif
            <span>Page {{ $page }} of {{ $pages }} · {{ number_format($total) }} leads</span>
            @if ($page < $pages)
                <a class="btn btn-small" href="{{ route('leads.index', array_filter(['band' => $band, 'page' => $page + 1])) }}">Next →</a>
            @endif
        </nav>
    @endif
@endsection
