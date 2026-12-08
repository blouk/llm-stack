# API Documentation

## Authentication
- Use JWT tokens with the `Authorization: Bearer <token>` header
- Tokens must be obtained via `/auth/login`

## Security Headers
- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `X-XSS-Protection: 1; mode=block`

## Rate Limiting
- 100 requests per minute per IP
- 429 Too Many Requests when exceeded

## Input Validation
- All inputs are sanitized and validated
- SQL injection and XSS attempts are rejected

## Audit Logging
- All requests are logged with:
  - Method
  - Path
  - Headers
  - Request data
  - Response status

## Security Requirements
- TLS 1.2+ for all communications
- Regular security audits
- Dependency vulnerability scanning
- CI/CD security checks