@extends('layouts.app')

@section('title', $lead['display_name'] ?: $lead['external_id'])

@section('content')
    @php($prediction = $lead['latest_prediction'])

    <p><a href="{{ route('leads.index') }}">← All leads</a></p>

    <div class="page-head">
        <div>
            <h1>{{ $lead['display_name'] ?: $lead['external_id'] }}</h1>
            <p class="muted">{{ $company['name'] }} · lead {{ $lead['external_id'] }} · added
                {{ \Illuminate\Support\Carbon::parse($lead['created_at'])->toFormattedDateString() }}</p>
        </div>
        <form method="POST" action="{{ route('leads.score', $lead['external_id']) }}">
            @csrf
            <button type="submit" class="btn btn-primary">Score this lead</button>
        </form>
    </div>

    <div class="grid">
        <section class="card">
            <h2>Score</h2>
            @if ($prediction)
                <div class="score">
                    <span class="score-value">{{ number_format($prediction['probability'] * 100, 1) }}%</span>
                    @include('partials.band', ['band' => $prediction['band']])
                </div>
                <p class="muted">
                    Estimated chance that this lead converts. Model {{ $prediction['model']['scope'] }}
                    v{{ $prediction['model']['version'] }}, scored
                    {{ \Illuminate\Support\Carbon::parse($lead['scored_at'] ?? $prediction['created_at'])->diffForHumans() }}.
                </p>

                <h3>Why</h3>
                <ul class="reasons">
                    @foreach ($prediction['reasons'] as $reason)
                        <li class="reason reason-{{ $reason['direction'] }}">
                            <span class="arrow" aria-hidden="true">{{ $reason['direction'] === 'raises' ? '▲' : '▼' }}</span>
                            <span>{{ $reason['text'] }}</span>
                        </li>
                    @endforeach
                </ul>
                <p class="hint">The three factors that moved this lead's score the most (SHAP values).
                    Every score is stored with its model version and time; scoring again with the same
                    model and the same details gives the same result.</p>
            @else
                <p class="empty">This lead has not been scored yet. Use “Score this lead”.</p>
            @endif
        </section>

        <section class="card">
            <h2>Lead details</h2>
            <dl class="details">
                @forelse ($lead['attributes'] as $field => $value)
                    <dt>{{ ucfirst(str_replace('_', ' ', $field)) }}</dt>
                    <dd>{{ is_float($value) ? rtrim(rtrim(number_format($value, 2), '0'), '.') : $value }}</dd>
                @empty
                    <dd class="muted">No details recorded.</dd>
                @endforelse
                <dt>Outcome</dt>
                <dd>
                    @if ($lead['converted'] === 1)
                        Converted
                    @elseif ($lead['converted'] === 0)
                        Not converted
                    @else
                        Open (no outcome yet)
                    @endif
                </dd>
            </dl>
            <p class="hint">Fields that were not provided are left out.</p>
        </section>
    </div>
@endsection
