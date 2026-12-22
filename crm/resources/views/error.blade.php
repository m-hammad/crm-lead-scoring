@extends('layouts.app')

@section('title', 'Problem')

@section('content')
    <section class="card error-card">
        <h1>{{ $status === 404 ? 'Not found' : 'Something went wrong' }}</h1>
        <p>{{ $exception->getMessage() }}</p>
        <p class="muted">Error code: {{ $exception->errorCode }}</p>
        <p><a class="btn" href="{{ route('leads.index') }}">Back to the leads</a></p>
    </section>
@endsection
