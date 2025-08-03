# Request Logs Folder

This folder contains JSON logs of all requests made to the `/hackrx/run` and `/hackrx/webhook` endpoints.

## File Format

Each request is logged as a separate JSON file with the following naming convention:
```
hackrx_run_YYYYMMDD_HHMMSS_microseconds.json
hackrx_webhook_YYYYMMDD_HHMMSS_microseconds.json
```

## Log Structure

Each log file contains:
- **timestamp**: ISO 8601 timestamp of the request
- **endpoint**: The API endpoint that was called
- **method**: HTTP method (POST)
- **client_ip**: IP address of the client making the request
- **api_key_preview**: First 10 characters of the API key used
- **headers**: Sanitized request headers (Authorization is redacted)
- **request_body**: Complete request payload including:
  - documents: Document URL(s)
  - questions: List of questions
  - question_count: Number of questions
  - callback_url: (webhook only) Callback URL if provided
- **metadata**: File metadata including size and version info

## Configuration

Request logging can be controlled via environment variables:
- `REQUEST_LOGGING_ENABLED`: Enable/disable logging (default: true)
- `REQUEST_LOG_FOLDER`: Folder name for logs (default: "requests")
- `REQUEST_LOG_MAX_SIZE_MB`: Maximum size per log file (default: 100MB)

## Management

Use the following API endpoints to manage logs:
- `GET /hackrx/logs/stats`: Get logging statistics
- `POST /hackrx/logs/cleanup`: Clean up old log files

## Security Notes

- API keys are redacted in logs (only first 10 characters shown)
- Authorization headers are marked as ***REDACTED***
- All logs are stored locally and not transmitted elsewhere
- Log files contain the complete request payload for debugging purposes

## Cleanup

The system automatically limits file sizes, but you may want to periodically clean up old logs to save disk space. Use the cleanup endpoint or manually delete old files as needed.
