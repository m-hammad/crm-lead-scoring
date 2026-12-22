@if ($band)
    <span class="band band-{{ $band }}">{{ ucfirst($band) }}</span>
@else
    <span class="band band-none">Not scored</span>
@endif
