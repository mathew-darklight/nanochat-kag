#!/bin/bash
# Watcher script: monitors wiggle sweep and auto-starts KAN sweep when done
# Run with: nohup bash watch_and_start_kan.sh > /home/ubuntu/kag/kan_watcher.log 2>&1 &

cd /home/ubuntu/kag/nanochat

WIGGLE_LOG="/home/ubuntu/kag/wiggle_sweep.log"
KAN_LOG="/home/ubuntu/kag/kan_sweep.log"
CHECK_INTERVAL=300  # Check every 5 minutes

echo "$(date): Watcher started. Monitoring wiggle sweep..."
echo "$(date): Will check every ${CHECK_INTERVAL}s for completion."

while true; do
    # Check if wiggle sweep is complete
    if grep -q "ALL 25 RUNS COMPLETE" "$WIGGLE_LOG" 2>/dev/null; then
        echo "$(date): Wiggle sweep COMPLETE! Starting KAN sweep..."

        # Small delay to ensure clean shutdown
        sleep 30

        # Start KAN sweep
        export NANOCHAT_BASE_DIR=/mnt/b200-fileshare/nanochat_cache
        nohup bash run_kan_sweep.sh > "$KAN_LOG" 2>&1 &
        KAN_PID=$!

        echo "$(date): KAN sweep launched with PID $KAN_PID"
        echo "$(date): Log file: $KAN_LOG"
        echo "$(date): Watcher exiting."
        exit 0
    fi

    # Check if wiggle sweep process is still running
    if ! pgrep -f "run_wiggle_sweep" > /dev/null; then
        # Process not running - check if it completed or crashed
        if grep -q "ALL 25 RUNS COMPLETE" "$WIGGLE_LOG" 2>/dev/null; then
            echo "$(date): Wiggle sweep already complete. Starting KAN sweep..."
            export NANOCHAT_BASE_DIR=/mnt/b200-fileshare/nanochat_cache
            nohup bash run_kan_sweep.sh > "$KAN_LOG" 2>&1 &
            echo "$(date): KAN sweep launched. Watcher exiting."
            exit 0
        else
            echo "$(date): WARNING - Wiggle sweep process not found and not marked complete!"
            echo "$(date): Check $WIGGLE_LOG for errors."
            # Don't exit - maybe it's between runs
        fi
    fi

    # Print status
    CURRENT_RUN=$(grep "^RUN " "$WIGGLE_LOG" 2>/dev/null | tail -1 || echo "unknown")
    echo "$(date): Wiggle sweep still running... ($CURRENT_RUN)"

    sleep $CHECK_INTERVAL
done
