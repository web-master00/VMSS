# Changelog

## 0.1.13

Recording timing. The segmentation model is unchanged, and AI training stays paused.

### Improvements

- A startup delay is no longer repeated on every later frame. The model measurement runs before FFmpeg and the audio input start. A frame that has already been captured is written when it is ready. The only extra wait is one 1/30 second after the previous write, so two pictures do not share one timestamp.
- Automatic model selection uses a sustained sample. It includes compositing, keeps the 95th percentile, and leaves 8 ms of headroom. A slower model is not chosen only because its median matches the frame budget.
- The diagnostic log reports the requested recording rate separately from the rate stored in the file. A slow file no longer looks like a perfect frame count. Segmented camera recordings are described as passthrough.

### Not yet validated on a physical webcam

- The camera open now asks the driver for four buffers and sets the frame rate again afterwards. On the previous one-buffer open, OpenCV reads were about 67–70 ms while the camera still reported 30 fps, and the direct FFmpeg path stored 25 fps from the same camera. The four-buffer request is intended to close that gap. It has not been recorded on physical hardware, so this release does not claim a higher camera frame rate.

### Still unresolved

- Furniture removal is unresolved. A chair, radiator, or similar object can still be kept with the person.
- Hair separation is unresolved. Fine edges are still the selfie model's matte.
- No new segmentation model, image filter, or pipeline redesign is included.
- The extra audio lead seen on the 2 fps recordings came from holding video frames. The roughly 250 ms lead that also appears on a healthy direct recording is unchanged. No fixed audio offset was added, and a microphone clap was not run for this release.

## 0.1.12

Recording performance. The segmentation model is unchanged.

### Improvements

- A portable C compositor is built into the Ubuntu package. Installing VMSS does not require a compiler. If that library is missing or is for another CPU, the previous OpenCV blend is used and a warning is written to the diagnostic log.
- The camera path now captures, segments, and writes on separate workers. The writer is the only thread that sends frames to FFmpeg.
- The matte is refined in float at the small size, converted to coverage once, and upsampled as 8-bit coverage. The full-frame float copy is gone.
- The writer sends the finished frame buffer straight into the encoder pipe.
- A camera-only recording keeps the frames that were actually painted. FFmpeg 4.4 gets `-vsync 0`. A newer FFmpeg that documents `-fps_mode` gets `-fps_mode passthrough`. Shutdown repeats the last picture once so the final frame is not dropped, and two writes are not placed on the same 30 fps timestamp.
- The diagnostic log records pipeline timings about every five seconds and once at the end of a background recording.

### Measured on the build machine

These numbers are from a 6-core machine replaying a file on a 30 fps clock. They are not a webcam recording.

- The previous single-thread path wrote about 14.5 unique frames per second with OpenCV and about 19.7 with the native compositor.
- With the split workers, a seated 1920×1080 clip, the selfie model, a solid color, and the preview output stored 1,796 of 1,802 frames in 60.03 seconds, about 29.9 fps.
- Blur still misses frames: 1,747 of 1,802 were stored in the same minute. The blur plate itself was about 13.7 ms median.
- Turning the preview off did not raise the rate.

### Known limitations

- Furniture removal is unresolved. A chair, radiator, or similar object can still be kept with the person.
- Hair separation is unresolved. Fine edges are still the selfie model's matte.
- No new segmentation model is included. Automatic and Performance mode still select MediaPipe selfie segmentation.
- The 29.9 fps figure is a replay on one machine. It is not a claim that every webcam, or the other test PC, records at 25–30 fps.
- A microphone clap against visible movement was not completed. No audio/video sync result is claimed for this release.
- Screen-plus-camera recordings do not use the new passthrough timestamp mode.
- The shipped `blend.so` is the x86-64 build produced while making the package. Another CPU architecture falls back to OpenCV.
