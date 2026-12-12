"""Hardened Nginx and Caddy reverse-proxy configuration snippet generators."""

from __future__ import annotations


def generate_nginx_snippet(
    *,
    upstream_host: str = "127.0.0.1",
    upstream_port: int = 8088,
    server_name: str = "ai.example.local",
) -> str:
    """Generate a hardened Nginx TLS reverse-proxy snippet with SSE streaming support."""
    return (
        f"server {{\n"
        f"    listen 443 ssl http2;\n"
        f"    server_name {server_name};\n\n"
        f"    add_header Strict-Transport-Security \"max-age=31536000; includeSubDomains\" always;\n"
        f"    add_header X-Content-Type-Options \"nosniff\" always;\n"
        f"    add_header X-Frame-Options \"DENY\" always;\n"
        f"    add_header Referrer-Policy \"no-referrer\" always;\n\n"
        f"    location / {{\n"
        f"        proxy_pass http://{upstream_host}:{upstream_port};\n"
        f"        proxy_http_version 1.1;\n"
        f"        proxy_set_header Host $host;\n"
        f"        proxy_set_header X-Real-IP $remote_addr;\n"
        f"        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;\n"
        f"        proxy_set_header X-Forwarded-Proto $scheme;\n"
        f"        proxy_buffering off;\n"
        f"        proxy_cache off;\n"
        f"        proxy_read_timeout 600s;\n"
        f"    }}\n"
        f"}}\n"
    )


def generate_caddy_snippet(
    *,
    upstream_host: str = "127.0.0.1",
    upstream_port: int = 8088,
    server_name: str = "ai.example.local",
) -> str:
    """Generate a hardened Caddy reverse-proxy snippet with automatic HTTPS and SSE flushing."""
    return (
        f"{server_name} {{\n"
        f"    header {{\n"
        f"        Strict-Transport-Security \"max-age=31536000; includeSubDomains\"\n"
        f"        X-Content-Type-Options \"nosniff\"\n"
        f"        X-Frame-Options \"DENY\"\n"
        f"        Referrer-Policy \"no-referrer\"\n"
        f"    }}\n\n"
        f"    reverse_proxy {upstream_host}:{upstream_port} {{\n"
        f"        flush_interval -1\n"
        f"    }}\n"
        f"}}\n"
    )
