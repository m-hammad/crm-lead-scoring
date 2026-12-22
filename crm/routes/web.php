<?php

use App\Http\Controllers\AdminController;
use App\Http\Controllers\CompanyController;
use App\Http\Controllers\LeadController;
use App\Http\Controllers\RescoreController;
use Illuminate\Support\Facades\Route;

Route::get('/', [LeadController::class, 'index'])->name('leads.index');
Route::get('/leads/{lead}', [LeadController::class, 'show'])->name('leads.show');
Route::post('/leads/{lead}/score', [LeadController::class, 'score'])->name('leads.score');

Route::post('/company', [CompanyController::class, 'switch'])->name('company.switch');

Route::post('/rescore', [RescoreController::class, 'store'])->name('rescore.store');
Route::get('/jobs/{job}', [RescoreController::class, 'show'])->whereNumber('job')->name('jobs.show');
Route::get('/jobs/{job}/progress', [RescoreController::class, 'progress'])->whereNumber('job')->name('jobs.progress');

Route::get('/admin', [AdminController::class, 'index'])->name('admin.index');
Route::post('/admin/checks', [AdminController::class, 'runChecks'])->name('admin.checks');
Route::get('/admin/drift-runs/{run}/report', [AdminController::class, 'report'])->whereNumber('run')->name('admin.report');
