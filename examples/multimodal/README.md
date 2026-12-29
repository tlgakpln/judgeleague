# Text, images and sound

The first three judge answers written by hand, some of them wrong on purpose. In `transcribe.yaml`
the model itself is under test: it writes down the recordings. The recordings are
synthetic speech and the chart is drawn by a script. Needs `GEMINI_API_KEY`; calls cost money
or count against your quota.

```bash
judgeleague run text.yaml
judgeleague run image.yaml
judgeleague run audio.yaml
judgeleague run transcribe.yaml
```

To use another judge, change `providers.judge.id`; it must accept images or audio.
