<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>@yield('title', 'Leads') · Demo CRM</title>
    <link rel="stylesheet" href="{{ asset('css/app.css') }}">
    @stack('head')
</head>
<body>
<header class="topbar">
    <div class="wrap topbar-inner">
        <a class="brand" href="{{ route('leads.index') }}">Demo CRM <span>with lead scoring</span></a>
        <nav class="nav">
            <a href="{{ route('leads.index') }}" @class(['active' => request()->routeIs('leads.*', 'jobs.*')])>Leads</a>
            @if ($adminEnabled)
                <a href="{{ route('admin.index') }}" @class(['active' => request()->routeIs('admin.*')])>Monitoring</a>
            @endif
        </nav>
        @if (count($companies) > 0)
            <form class="switcher" method="POST" action="{{ route('company.switch') }}">
                @csrf
                <label for="company">Company</label>
                <select id="company" name="company" onchange="this.form.submit()">
                    @foreach ($companies as $slug)
                        <option value="{{ $slug }}" @selected($slug === $currentCompany)>{{ $slug }}</option>
                    @endforeach
                </select>
                <noscript><button type="submit" class="btn btn-small">Switch</button></noscript>
            </form>
        @endif
    </div>
</header>

<div class="demo-note">
    <div class="wrap">
        Portfolio demo. The companies are simulated and the leads are synthetic or come from a public
        dataset. No real clients or users.
    </div>
</div>

<main class="wrap">
    @if (session('status'))
        <div class="flash" role="status">{{ session('status') }}</div>
    @endif
    @if ($errors->any())
        <div class="flash flash-error" role="alert">{{ $errors->first() }}</div>
    @endif

    @yield('content')
</main>

<footer class="wrap footer">
    Every score comes from the lead-scoring API. This CRM stores no leads and no models of its own.
</footer>
</body>
</html>
