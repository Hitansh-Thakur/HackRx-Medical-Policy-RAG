import os
import json
import asyncio
from datetime import datetime
from typing import Any, Dict, Optional
from pathlib import Path
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)

class RequestLogger:
    """Service to log incoming requests to JSON files"""
    
    def __init__(self):
        self.log_folder = Path(settings.REQUEST_LOG_FOLDER)
        self.max_file_size = settings.REQUEST_LOG_MAX_SIZE_MB * 1024 * 1024
        self.enabled = settings.REQUEST_LOGGING_ENABLED
        
        # Create requests folder if it doesn't exist
        if self.enabled:
            self._ensure_log_folder_exists()
            logger.info(f"Request logging enabled - Folder: {self.log_folder}")
        else:
            logger.info("Request logging disabled")
    
    def _ensure_log_folder_exists(self):
        """Create the requests folder if it doesn't exist"""
        try:
            self.log_folder.mkdir(exist_ok=True)
            logger.debug(f"Request log folder ensured: {self.log_folder}")
        except Exception as e:
            logger.error(f"Failed to create request log folder: {e}")
            raise
    
    def _generate_filename(self, endpoint: str, timestamp: datetime) -> str:
        """Generate a unique filename for the request log"""
        # Format: requests/hackrx_run_20250803_144530_123456.json
        timestamp_str = timestamp.strftime("%Y%m%d_%H%M%S_%f")
        safe_endpoint = endpoint.replace("/", "_").replace("-", "_")
        return f"{safe_endpoint}_{timestamp_str}.json"
    
    def _create_request_log(self, 
                           endpoint: str,
                           request_data: Dict[str, Any],
                           headers: Dict[str, str],
                           client_ip: Optional[str] = None,
                           api_key_preview: Optional[str] = None) -> Dict[str, Any]:
        """Create a structured log entry"""
        timestamp = datetime.utcnow()
        
        log_entry = {
            "timestamp": timestamp.isoformat() + "Z",
            "endpoint": endpoint,
            "method": "POST",
            "client_ip": client_ip or "unknown",
            "api_key_preview": api_key_preview or "unknown",
            "headers": {
                # Only log safe headers
                "content-type": headers.get("content-type", ""),
                "user-agent": headers.get("user-agent", ""),
                "authorization": "***REDACTED***" if headers.get("authorization") else None
            },
            "request_body": request_data,
            "metadata": {
                "app_version": settings.API_VERSION,
                "log_version": "1.0",
                "file_size_check": "pending"
            }
        }
        
        return log_entry, timestamp
    
    async def log_request(self,
                         endpoint: str,
                         request_data: Dict[str, Any],
                         headers: Dict[str, str],
                         client_ip: Optional[str] = None,
                         api_key_preview: Optional[str] = None) -> Optional[str]:
        """
        Log a request to a JSON file
        
        Args:
            endpoint: The API endpoint being called
            request_data: The request payload as a dictionary
            headers: Request headers
            client_ip: Client IP address
            api_key_preview: First 10 characters of API key for identification
            
        Returns:
            Path to the created log file or None if logging is disabled/failed
        """
        if not self.enabled:
            return None
            
        try:
            # Create log entry
            log_entry, timestamp = self._create_request_log(
                endpoint, request_data, headers, client_ip, api_key_preview
            )
            
            # Generate filename
            filename = self._generate_filename(endpoint, timestamp)
            file_path = self.log_folder / filename
            
            # Convert to JSON and check size
            log_json = json.dumps(log_entry, indent=2, ensure_ascii=False)
            log_size = len(log_json.encode('utf-8'))
            
            # Update metadata with actual size
            log_entry["metadata"]["file_size_bytes"] = log_size
            log_entry["metadata"]["file_size_check"] = "ok" if log_size <= self.max_file_size else "oversized"
            
            # Re-serialize with updated metadata
            log_json = json.dumps(log_entry, indent=2, ensure_ascii=False)
            
            # Write to file asynchronously
            await self._write_log_file(file_path, log_json)
            
            logger.debug(f"Request logged to: {file_path} ({log_size} bytes)")
            return str(file_path)
            
        except Exception as e:
            logger.error(f"Failed to log request: {e}")
            return None
    
    async def _write_log_file(self, file_path: Path, content: str):
        """Write log content to file asynchronously"""
        def write_file():
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
        
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, write_file)
    
    def get_log_stats(self) -> Dict[str, Any]:
        """Get statistics about logged requests"""
        if not self.enabled:
            return {"enabled": False}
            
        try:
            log_files = list(self.log_folder.glob("*.json"))
            total_size = sum(f.stat().st_size for f in log_files)
            
            return {
                "enabled": True,
                "log_folder": str(self.log_folder),
                "total_files": len(log_files),
                "total_size_bytes": total_size,
                "total_size_mb": round(total_size / (1024 * 1024), 2),
                "latest_log": max(log_files, key=lambda f: f.stat().st_mtime).name if log_files else None
            }
        except Exception as e:
            logger.error(f"Failed to get log stats: {e}")
            return {"enabled": True, "error": str(e)}
    
    def cleanup_old_logs(self, max_files: int = 1000) -> int:
        """Clean up old log files if there are too many"""
        if not self.enabled:
            return 0
            
        try:
            log_files = list(self.log_folder.glob("*.json"))
            
            if len(log_files) <= max_files:
                return 0
            
            # Sort by modification time (oldest first)
            log_files.sort(key=lambda f: f.stat().st_mtime)
            
            # Remove oldest files
            files_to_remove = log_files[:len(log_files) - max_files]
            removed_count = 0
            
            for file_path in files_to_remove:
                try:
                    file_path.unlink()
                    removed_count += 1
                except Exception as e:
                    logger.warning(f"Failed to remove old log file {file_path}: {e}")
            
            logger.info(f"Cleaned up {removed_count} old request log files")
            return removed_count
            
        except Exception as e:
            logger.error(f"Failed to cleanup old logs: {e}")
            return 0

# Global instance
request_logger = RequestLogger()
