# RWSC-Fusion API Specification

## Base URL

```
http://localhost:8000/api/v1
```

## Authentication

### POST /auth/register
Register a new user.

**Body:**
```json
{
  "username": "string",
  "email": "user@example.com",
  "password": "string"
}
```

**Response (201):**
```json
{
  "id": "uuid",
  "username": "string",
  "email": "string",
  "full_name": null,
  "is_active": true,
  "is_superuser": false,
  "created_at": "datetime"
}
```

### POST /auth/login
Login and receive JWT token (OAuth2 password flow).

**Body (form-data):** `username`, `password`

**Response:**
```json
{
  "access_token": "jwt-token",
  "token_type": "bearer"
}
```

### GET /auth/me
Get current user info. Requires `Authorization: Bearer <token>`.

## Fusion

### POST /fusion/single
Create a single fusion job.

**Body:**
```json
{
  "baggage_image_url": "https://minio/.../baggage.png",
  "threat_image_url": "https://minio/.../threat.png",
  "mask_image_url": "https://minio/.../mask.png",
  "threat_transform": {
    "x": 100,
    "y": 150,
    "scale": 1.2,
    "rotation": 15
  }
}
```

**Response (202):**
```json
{
  "id": "uuid",
  "type": "single",
  "status": "queued",
  "progress": 0,
  "created_at": "datetime",
  "updated_at": "datetime"
}
```

### POST /fusion/batch
Create batch fusion jobs.

**Body:**
```json
{
  "pairs": [
    {
      "baggage_image_url": "url1",
      "threat_image_url": "url2",
      "mask_image_url": "url3"
    }
  ]
}
```

**Response (202):** Array of job objects.

## Jobs

### GET /jobs/{job_id}
Get job status and results.

**Response:**
```json
{
  "id": "uuid",
  "type": "single",
  "status": "completed",
  "result_image_url": "...",
  "metrics": {
    "QE": 0.85,
    "Qabf": 0.72,
    "EI": 45.3,
    "PSNR_overall": 28.7,
    "PSNR_overlap": 25.3,
    "PSNR_non_overlap": 32.1
  },
  "progress": 100,
  "created_at": "datetime",
  "completed_at": "datetime"
}
```

### GET /jobs/?page=1&page_size=20&status=completed
List user's jobs with pagination and optional status filter.

### POST /jobs/{job_id}/cancel
Cancel a queued or processing job.

### DELETE /jobs/{job_id}
Delete a completed/failed job.

## Storage

### POST /storage/presigned-url
Get presigned URLs for direct upload.

**Body:**
```json
{
  "filename": "image.png",
  "content_type": "image/png"
}
```

**Response:**
```json
{
  "upload_url": "https://minio/...?presigned-params",
  "download_url": "https://minio/...",
  "object_name": "uploads/uuid/uuid/image.png"
}
```

## Health

### GET /health
**Response:** `{"status": "ok", "version": "1.0.0"}`

## Error Responses

All errors return:
```json
{
  "detail": "Error description"
}
```

HTTP Status Codes:
- 200: Success
- 201: Created
- 202: Accepted (queued)
- 400: Bad Request
- 401: Unauthorized
- 403: Forbidden
- 404: Not Found
- 500: Internal Server Error