# Privacy and security

- No facial recognition, biometric identification, personal criminality score, device tracking, covert camera activation, or autonomous enforcement is implemented.
- Camera configuration is metadata-only. The API does not connect to submitted streams. Only operators may add camera entries after confirming authorization.
- Camera URL userinfo is rejected to avoid storing embedded stream credentials.
- Video uploads have byte/frame limits, are sampled locally for visual-change statistics, and the temporary file is deleted after handling. No event detector is installed and the statistics never generate safety claims or alerts.
- Incident descriptions should not contain direct identifiers. Geographic outputs are supplied by the user; aggregate or coarsen locations before real use.
- Passwords use scrypt with per-password random salts. API tokens are HMAC-signed and expire. Configure a unique random secret key and strong admin password outside source control.
- API data routes require bearer tokens. Mutations require operator/admin roles and write audit records.
- SQLite is suitable only for local prototyping. Use TLS, managed secrets, restricted network access, backups, retention controls, and security review before a deployment.
- Records currently have no automatic retention/deletion job. An authorized operator must manage retention; do not upload personal/sensitive data until a lawful retention policy exists.
- Emergency notification and dispatch integrations are not present. Human verification is required for non-emergency intervention; this prototype is not an emergency service.
