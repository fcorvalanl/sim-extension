# Escenas
 
Cada carpeta `data/scenes/<escena>/` contiene una escena 3D para Sionna RT y los datos que
necesita la movilidad de los receptores. Las escenas se construyen desde OpenStreetMap con
`scripts/build_scene.py`, de forma reproducible: la configuración, los datos descargados y
el resultado quedan en el repositorio.
 
| Carpeta | Contenido |
|---|---|
| `usach/` | Escena propia de la USACH y su entorno (Estación Central, Santiago) |
| `usach_autores/` | Red peatonal y zonas para la escena de Environment-drones (`Mapas-Sionna/xx-aaa.xml`) |
 
Ambas usan **el mismo sistema de coordenadas**: una proyección transversal de Mercator
centrada en (−33,4479271; −70,6854952), el origen de la escena de los autores, estimado con
`scripts/align_scene.py`. Una misma coordenada es el mismo lugar en las dos escenas.
 
## Entorno
 
Las escenas se construyen en un entorno virtual separado del de los experimentos, para no
alterar sus versiones. Se necesita conexión a internet.
 
```bash
python3.11 -m venv ~/tesis/venv-escenas
source ~/tesis/venv-escenas/bin/activate
pip install osmnx geopandas trimesh pyproj mapbox_earcut
```
 
La validación (`scene_survey.py`, `find_altitude.py`) se ejecuta en el entorno de experimentos.
 
## Archivos de una escena
 
| Archivo | Lo crea | Contenido |
|---|---|---|
| `config.json` | A mano | Centro del área, origen, proyección, extensión, reglas de altura y materiales |
| `height_overrides.json` | A mano | Correcciones de altura, con su fuente |
| `safe_zones.geojson` | A mano | Zonas de seguridad en latitud y longitud |
| `raw/buildings_osm.geojson` | Script | Edificios tal como se descargaron de OpenStreetMap |
| `scene.xml`, `meshes/` | Script | La escena para Sionna RT y el simulador |
| `buildings_local.geojson` | Script | Edificios en coordenadas locales, con su altura y el origen de esta |
| `walk_network.json` | Script | Red peatonal del área de servicio |
| `safe_zones_local.json` | Script | Zonas de seguridad en coordenadas locales |
| `tall_buildings.json` | Script | Edificios de 20 m o más, para revisar sus alturas |
| `metadata.json` | Script | Coordenadas, área de servicio, fecha, versiones, conteos y origen de las alturas |
 
Guardar todos en git, incluidos `raw/` y `meshes/`: así la escena se puede usar o regenerar
exactamente igual aunque OpenStreetMap cambie.
 
## Configuración (`config.json`)
 
| Campo | Significado |
|---|---|
| `center_lat`, `center_lon` | Centro del área de servicio |
| `side_m` | Lado del área de servicio (1 000 m) |
| `projection` | `utm` (UTM 19S) o `tmerc` (transversal de Mercator, como Blosm) |
| `origin_lat`, `origin_lon` | Punto que queda en (0, 0); si no se indica, el centro del área |
| `origin_source` | De dónde se obtuvo el origen |
| `scene_bbox_local` | Extensión de la escena en metros; si no se indica, el área más `margin_m` |
| `level_height_m` | Altura por piso (3 m) |
| `default_height_by_type` | Altura por defecto según el tipo de edificio |
| `tall_threshold_m` | Desde esta altura, el material es `material_tall`; bajo ella, `material_low` |
| `height_overrides` | Ruta del archivo de correcciones de altura |
| `safe_zones_geojson` | Ruta del archivo de zonas de seguridad |
 
## Construir la escena propia
 
```bash
source ~/tesis/venv-escenas/bin/activate
python scripts/build_scene.py data/scenes/usach/config.json
```
 
Al terminar imprime los metadatos. Revisar:
 
- `height_sources`: qué fracción de las alturas viene de cada regla.
- `height_max_m` y `tall_buildings.json`: los edificios altos.
- `service_center_local`: el centro del área de servicio, (203,5; −196,0) m en la USACH.
## Alturas de los edificios
 
Cada edificio recibe la altura de la primera regla disponible:
 
1. Corrección manual (`height_overrides.json`).
2. Etiqueta `height` de OpenStreetMap.
3. Etiqueta `building:levels` × `level_height_m`.
4. Valor por defecto según el tipo de edificio.
OpenStreetMap rara vez registra alturas en Santiago, así que conviene corregir manualmente al
menos las torres (ver `tall_buildings.json`) y los edificios del campus. Para cada uno:
 
1. Abrir `raw/buildings_osm.geojson` en geojson.io o QGIS y hacer clic en el edificio: sus
   propiedades `element` e `id` forman la clave, por ejemplo `way/123456789`.
2. Contar sus pisos (Google Street View o Google Earth 3D) o consultar otra fuente confiable.
3. Agregarlo a `height_overrides.json`, con `levels` o `height_m`, y su fuente:
```json
{
  "buildings": {
    "way/123456789": {"levels": 32, "source": "Conteo de pisos en Street View, 2026-10"}
  }
}
```
 
4. Reconstruir la escena. Las alturas corregidas aparecen como `manual` en `height_sources`.
## Zonas de seguridad
 
1. Abrir geojson.io, ubicarse en el área y dibujar un polígono por zona.
2. Agregar a cada zona la propiedad `name` (por ejemplo, `"Explanada central"`).
3. Guardar como `data/scenes/usach/safe_zones.geojson`.
4. Convertir a coordenadas locales, sin reconstruir la escena:
```bash
python scripts/build_scene.py data/scenes/usach/config.json --zones-only
python scripts/build_scene.py data/scenes/usach_autores/config.json --network-only
```
 
Idealmente, las zonas corresponden al plan de emergencia de la institución. Para que la
evacuación termine dentro del episodio (300 s), deben quedar a menos de unos 300 m de
recorrido de la mayor parte del área.
 
## Escena de los autores (Environment-drones)
 
La geometría es la de `Environment-drones/Mapas-Sionna/xx-aaa.xml`. Esta carpeta solo genera
su red peatonal y sus zonas, en sus coordenadas:
 
```bash
python scripts/build_scene.py data/scenes/usach_autores/config.json --network-only
```
 
El origen de esa escena se estimó así (en el entorno de escenas, después de construir la
escena propia, que descarga los datos de OpenStreetMap):
 
```bash
python scripts/align_scene.py ../Environment-drones/Mapas-Sionna/xx-aaa.xml \
    data/scenes/usach/raw/buildings_osm.geojson
```
 
## Validación
 
En el entorno de experimentos:
 
```bash
source ~/tesis/venv/bin/activate
 
# Fracción construida, alturas y prueba en el simulador, sobre el área de servicio
python scripts/scene_survey.py data/scenes/usach/scene.xml --area data/scenes/usach --nombre usach_propia --sim
 
# Comparación con la escena de los autores sobre la misma área
python scripts/scene_survey.py ../Environment-drones/Mapas-Sionna/xx-aaa.xml \
    --area data/scenes/usach_autores --nombre usach_autores --sim
python scripts/compare_scenes.py analysis/scenes/usach_propia.json analysis/scenes/usach_autores.json
 
# Altura de vuelo sin colisiones en el área de servicio
python scripts/find_altitude.py usach 100 110 120
```
 
La altura de vuelo elegida se fija en `sim_extension/scenarios.py`, igual en todos los
escenarios de la misma escena.
 
## Agregar una escena nueva
 
1. Crear `data/scenes/<escena>/config.json`, copiando el de `usach` y cambiando el nombre, el
   centro, la carpeta de salida y el origen (o quitándolo, para centrar la escena en el área).
2. Construirla, corregir sus alturas y dibujar sus zonas, como arriba.
3. Validarla con `scene_survey.py` y `find_altitude.py`.
4. Agregar sus escenarios en `sim_extension/scenarios.py`.
## Licencia de los datos
 
Datos de edificios y calles: © colaboradores de OpenStreetMap, disponibles bajo la licencia
Open Database License (ODbL). Toda escena derivada de estos datos debe atribuirlos.
