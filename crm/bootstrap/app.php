<?php

use App\Services\ApiException;
use Illuminate\Foundation\Application;
use Illuminate\Foundation\Configuration\Exceptions;
use Illuminate\Foundation\Configuration\Middleware;
use Illuminate\Http\Request;

return Application::configure(basePath: dirname(__DIR__))
    ->withRouting(
        web: __DIR__.'/../routes/web.php',
        commands: __DIR__.'/../routes/console.php',
        health: '/up',
    )
    ->withMiddleware(function (Middleware $middleware): void {
        //
    })
    ->withExceptions(function (Exceptions $exceptions): void {
        $exceptions->shouldRenderJsonWhen(
            fn (Request $request) => $request->is('api/*') || $request->expectsJson(),
        );

        // API problems (unreachable, lead not found, invalid key...) get a readable page.
        $exceptions->dontReport(ApiException::class);
        $exceptions->render(function (ApiException $e, Request $request) {
            $status = in_array($e->status, [400, 401, 403, 404, 409, 422], true) ? $e->status : 503;
            if ($request->expectsJson()) {
                return response()->json(['error' => $e->errorCode, 'message' => $e->getMessage()], $status);
            }

            return response()->view('error', ['exception' => $e, 'status' => $status], $status);
        });
    })->create();
