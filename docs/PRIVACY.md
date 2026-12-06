# Privacy and security

- No facial recognition, biometric identification, personal criminality score, device tracking, covert camera activation, or autonomous enforcement is implemented.
- Camera configuration is metadata-only. The API does not connect to submitted streams. Only operators may add camera entries after confirming authorization.
- Camera URL userinfo is rejected to avoid storing embedded stream credentials.
- Video uploads have byte/frame limits, are sampled locally, and the temporary video file is deleted after handling. Optional Gemini visual review is disabled unless the operator explicitly selects it and configures a server-side API key; when enabled, up to four extracted still frames are sent to the configured provider. Review the provider's current data-use and retention terms before enabling this for sensitive footage. The model returns fallible descriptions and review-priority suggestions, not verified events, criminality, identity, or danger scores. Keep human review mandatory.
- Incident descriptions should not contain direct identifiers. Geographic outputs are supplied by the user; aggregate or coarsen locations before real use.
- Passwords use scrypt with per-password random salts. API tokens are HMAC-signed and expire. Configure a unique random secret key and strong admin password outside source control.
- API data routes require bearer tokens. Mutations require operator/admin roles and write audit records.
- SQLite is suitable only for local prototyping. Use TLS, managed secrets, restricted network access, backups, retention controls, and security review before a deployment.
- Records currently have no automatic retention/deletion job. An authorized operator must manage retention; do not upload personal/sensitive data until a lawful retention policy exists. Avoid uploading footage containing identifiable people unless you have appropriate authorization, notice, and a documented retention basis. Avoid uploading footage containing identifiable people unless you have appropriate authorization, notice, and a documented retention basis.
- Emergency notification and dispatch integrations are not present. Human verification is required for non-emergency intervention; this prototype is not an emergency service.
