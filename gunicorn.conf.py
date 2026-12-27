# Allow slow upstream provider responses to complete without changing other Gunicorn defaults.
timeout = 120
# Sync workers cannot send heartbeats while blocked in the provider SDK. A small
# gthread pool lets one request stream heartbeats while another waits upstream;
# the finite pool also bounds concurrency. Keep the provider timeout unchanged.
worker_class = "gthread"
threads = 4
