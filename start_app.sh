#!/bin/bash

# --- Configuration ---
HOST_PORT=7861
CONTAINER_PORT=7861
CONTAINER_NAME="ct-segment-app"
IMAGE_NAME="khanmctsegment:latest"
VOLUME_MAP="/home/khanm2004/workfolder/test_folder_0/pvt_v2_b3.pth:/workspace/pvt_v2_b3.pth:ro"
WAIT_TIME=15 # Seconds to wait for model/server initialization

echo "--- Starting CT Segmentation App ---"

# 1. Ensure any previous container with the same name is stopped and removed
if docker ps -a --format '{{.Names}}' | grep -q "$CONTAINER_NAME"; then
    echo "Stopping and removing old container: $CONTAINER_NAME"
    docker stop "$CONTAINER_NAME"
    docker rm "$CONTAINER_NAME"
fi

# 2. Run the new container in detached mode (-d)
echo "Running Docker container: $IMAGE_NAME on port $HOST_PORT"
docker run -d --rm -p ${HOST_PORT}:${CONTAINER_PORT} \
  -v ${VOLUME_MAP} \
  --name "$CONTAINER_NAME" "$IMAGE_NAME"

# 3. Wait for the application to initialize inside the container
echo "Waiting $WAIT_TIME seconds for Gradio/Model to fully load..."
sleep $WAIT_TIME

# 4. Send the required 'kick' request from the host to ensure network binding is active
echo "Sending network wake-up request to http://localhost:${HOST_PORT}/"
# Curl silently checks the endpoint, forcing the lazy network stack to bind
curl -I -s http://0.0.0.0:${HOST_PORT}/ > /dev/null

echo "--- Launch Complete ---"
echo "✅ Application should now be fully accessible."
echo "URL: http://localhost:${HOST_PORT}"
