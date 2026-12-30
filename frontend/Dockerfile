# Bullseye web front: builds the Vite app and serves it with Caddy, which also
# reverse-proxies the API to the backend and handles HTTPS.
FROM node:22.12.0-alpine AS build
WORKDIR /src
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM caddy:2.10.0-alpine
COPY Caddyfile /etc/caddy/Caddyfile
COPY --from=build /src/dist /srv
