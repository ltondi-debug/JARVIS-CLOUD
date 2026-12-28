# Allow slow upstream provider responses to complete without changing other Gunicorn defaults.
# Le foto possono impiegare oltre 2 minuti sui modelli gratuiti: 120s le
# tagliava con "The operation was aborted" (28/12/2026). 300s da margine
# senza cambiare altro; le risposte normali restano molto piu veloci.
timeout = 300
# Sync workers cannot send heartbeats while blocked in the provider SDK. A small
# gthread pool lets one request stream heartbeats while another waits upstream;
# the finite pool also bounds concurrency. Keep the provider timeout unchanged.
worker_class = "gthread"
threads = 4
