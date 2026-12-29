# Text, images and sound

Judge metrics on answers written by hand, some of them wrong on purpose. The recordings are
synthetic speech and the chart is drawn by a script. Needs `GEMINI_API_KEY`; calls cost money
or count against your quota.

```bash
judgeleague run text.yaml
judgeleague run image.yaml
judgeleague run audio.yaml
```

To use another judge, change `providers.judge.id`; it must accept images or audio.
