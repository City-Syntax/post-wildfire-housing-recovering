# Street View panorama identifiers

`panorama_ids.csv` lists panorama references for the study buildings.
`model_input_images.csv` lists the classification images in chronological order,
with file hashes identifying the source images.

Fields include the building ID (`crash_id`), panorama ID, capture date, pre/post-fire
phase, camera heading, relative image filename and a Google Maps viewing link.
Dates retain the precision of the source records; a day of `01` can denote
month-level capture metadata.

Retrieve a selected view with your own Google Maps API key:

```bash
python code/streetview_api_example.py --panoid PANO_ID --heading HEADING --output local_data/images/BUILDING/PANO_ID_HEADING.jpg
```

Use the exact relative `image_file` value when naming files for the model API
interface.

Google documents panorama IDs as exempt from the Street View caching restriction:
[Street View policies](https://developers.google.com/maps/documentation/streetview/policies).
The identifier-based release follows the approach used by
[G3 Geolocation via Guidebook Grounding](https://github.com/g-luo/geolocation_via_guidebook_grounding).
See also [image metadata](https://developers.google.com/maps/documentation/streetview/metadata).
