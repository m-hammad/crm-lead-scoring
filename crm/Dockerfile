# The demo CRM: Laravel + Blade, served by Apache. Build context: ./crm
#   docker build --target runtime crm    the image docker compose runs
#   docker build --target test crm       runs the PHP tests during the build (used by CI)

# PHP dependencies from the committed composer.lock (Composer's official image).
FROM composer:2 AS vendor
WORKDIR /app
COPY composer.json composer.lock ./
RUN --mount=type=cache,target=/tmp/cache \
    composer install --no-dev --no-scripts --no-autoloader --prefer-dist --no-interaction --no-progress
COPY . .
RUN composer dump-autoload --no-dev --optimize --classmap-authoritative --no-scripts \
    && php artisan package:discover

FROM vendor AS dev-vendor
RUN --mount=type=cache,target=/tmp/cache \
    composer install --no-scripts --prefer-dist --no-interaction --no-progress \
    && composer dump-autoload --optimize --no-scripts \
    && php artisan package:discover

# Runtime: Apache + PHP 8.4 (the locked packages need PHP >= 8.4.1), as an unprivileged user.
FROM php:8.4-apache AS runtime
ENV APACHE_DOCUMENT_ROOT=/var/www/html/public
RUN sed -ri -e 's!/var/www/html!${APACHE_DOCUMENT_ROOT}!g' /etc/apache2/sites-available/*.conf \
    && sed -ri -e 's!/var/www/!${APACHE_DOCUMENT_ROOT}!g' /etc/apache2/apache2.conf /etc/apache2/conf-available/*.conf \
    && sed -ri -e 's!^Listen 80$!Listen 8080!' /etc/apache2/ports.conf \
    && sed -ri -e 's!<VirtualHost \*:80>!<VirtualHost *:8080>!' /etc/apache2/sites-available/000-default.conf \
    && echo 'ServerName localhost' > /etc/apache2/conf-available/servername.conf \
    && a2enconf servername \
    && a2enmod rewrite \
    && mv "$PHP_INI_DIR/php.ini-production" "$PHP_INI_DIR/php.ini"
WORKDIR /var/www/html
COPY --from=vendor --chown=www-data:www-data /app /var/www/html
USER www-data
EXPOSE 8080
# Cache config, routes and views (with the container's environment), then start Apache.
CMD ["sh", "-c", "php artisan optimize && exec apache2-foreground"]

# Tests run on the runtime image, with the development dependencies added. Laravel looks for a
# .env file at boot; the tests take their settings from phpunit.xml and tests/TestCase.php, so
# an empty file is enough (without it the test runner reports a warning for every test).
FROM runtime AS test
COPY --from=dev-vendor --chown=www-data:www-data /app /var/www/html
RUN touch .env && php artisan test
