<?php

namespace App\Services;

use Illuminate\Http\Client\Response;
use RuntimeException;

/**
 * An error from the scoring API (or the API being unreachable), with a message that can be
 * shown to the user as is.
 */
class ApiException extends RuntimeException
{
    public function __construct(
        string $message,
        public readonly int $status = 502,
        public readonly string $errorCode = 'api_error',
        public readonly array $details = [],
    ) {
        parent::__construct($message);
    }

    public static function fromResponse(Response $response): self
    {
        $body = $response->json() ?? [];
        $message = is_array($body) && isset($body['message'])
            ? (string) $body['message']
            : "The scoring API answered with HTTP {$response->status()}.";

        return new self(
            $message,
            $response->status(),
            is_array($body) ? (string) ($body['error'] ?? 'api_error') : 'api_error',
            is_array($body) && is_array($body['details'] ?? null) ? $body['details'] : [],
        );
    }

    public static function unreachable(): self
    {
        return new self(
            'The scoring API is not reachable right now. If you just ran "docker compose up", '
            .'it may still be training the first models: try again in a minute.',
            503,
            'api_unreachable',
        );
    }
}
