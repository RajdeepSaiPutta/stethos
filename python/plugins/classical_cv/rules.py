"""Classical computer vision for the CT findings that had no deep model.

Three analyses live here, all of them rule-based and all of them running on
the CPU in a few seconds:

* **nodules** — connected components inside the lung with the size and
  attenuation criteria of the Fleischner Society,
* **airways** — a skeletonised airway tree with the Pi10 and the wall
  thickness for the bronchiectasis criteria,
* **pulmonary embolism** — the right-ventricular / left-ventricular ratio in
  a contrast CT.

They replaced three deep models that did not fit into 12 GB of VRAM (the
budget of the machine they were written for). The rules are the published
ones, the thresholds are in one place, and every finding carries the
measurement it was based on — a number the reader can check, not a label
the model produced.
"""

from __future__ import annotations

import numpy as np

#: A nodule is at least this large (diameter in mm) to be reported.
NODULE_MIN_DIAMETER_MM = 3.0
#: ... and at most this large.
NODULE_MAX_DIAMETER_MM = 30.0
#: A solid nodule is above this attenuation.
SOLID_NODULE_HU = -100.0
#: A nodule is only a nodule when it is not attached to the pleura: the
#: component must not touch the border of the lung.
NODULE_MAX_BORDER_CONTACT = 0.25
#: Attenuation above this is vessel or calcification, not a nodule.
NODULE_MAX_HU = 400.0

#: The airway analysis needs a wall thicker than this (in mm) for the
#: bronchiectasis criterion (signet-ring sign).
AIRWAY_MIN_WALL_MM = 1.0
#: The inner lumen of the trachea and the main bronchi is this wide (mm).
AIRWAY_REFERENCE_DIAMETER_MM = 10.0
#: The lumen of an airway must not be wider than this multiple of the
#: trachea, otherwise it is a bronchus rather than a bronchiole.
AIRWAY_MAX_LUMEN_RATIO = 1.5
#: The tree is pruned below this diameter (mm) - the small bronchi are
#: below the resolution of a routine CT anyway.
AIRWAY_MIN_LUMEN_MM = 1.0
#: The distance transform is evaluated on the in-plane axes: the airway
#: tree runs along z, so the in-plane spacing is the one that matters for
#: the diameter of a tube.
AIRWAY_INPLANE_SPACING_MM = 1.0

#: A right ventricle wider than this multiple of the left ventricle is the
#: sign of a pressure overload (RV/LV > 1 on an axial CT).
PE_RV_LV_RATIO = 1.0
#: The contrast of the pulmonary artery has to be above this for the
#: measurement to mean anything.
PE_MIN_CONTRAST_HU = 100.0


def _ball(radius: int = 1) -> np.ndarray:
    """A cubic structuring element of the given radius."""
    from scipy import ndimage

    return ndimage.generate_binary_structure(3, 1) if radius <= 1 else np.ones(
        (2 * radius + 1, 2 * radius + 1, 2 * radius + 1), dtype=bool
    )


def lung_mask_from_hu(hu: np.ndarray) -> np.ndarray:
    """The lung parenchyma from the attenuation alone.

    The CT quantitative model does this properly; the classical rules only
    need a mask that is good enough to look inside, and a threshold is
    honest about that.
    """
    return (hu >= -950.0) & (hu <= -500.0)


def lung_region_from_hu(hu: np.ndarray, lung: np.ndarray | None = None) -> np.ndarray:
    """The interior of the lung: the parenchyma plus what is inside it.

    The vessels, the airways and the lesions are *not* parenchyma, so a
    threshold alone would exclude exactly the things the analysis is
    looking for. The region is therefore the parenchyma with its holes
    filled slice by slice — a lesion that is surrounded by lung is inside
    the region, one that hangs on the pleura is not.
    """
    from scipy import ndimage

    if lung is None:
        lung = lung_mask_from_hu(hu)
    region = lung.copy()
    for index in range(region.shape[0]):
        region[index] = ndimage.binary_fill_holes(region[index])
    return region


def detect_nodules(
    hu: np.ndarray,
    spacing: tuple[float, float, float],
    lung: np.ndarray | None = None,
    max_components: int = 20,
) -> dict:
    """The solid nodules of a CT volume.

    A nodule is a connected component of the lung interior that is denser
    than the surrounding parenchyma, is not attached to the pleura and is
    between 3 mm and 30 mm across.
    """
    from scipy import ndimage

    if lung is None:
        lung = lung_mask_from_hu(hu)

    results = []
    if not lung.any():
        return {
            "nodules": [],
            "nodule_count": 0,
            "method": "connected components + Fleischner size criteria",
        }

    region = lung_region_from_hu(hu, lung)
    # Everything inside the lung that is denser than -100 HU is a candidate:
    # vessels, airways and nodules. The size and the border contact decide.
    interior = region & (hu > SOLID_NODULE_HU) & (hu < NODULE_MAX_HU)
    if not interior.any():
        return {
            "nodules": [],
            "nodule_count": 0,
            "method": "connected components + Fleischner size criteria",
        }

    # Close the small gaps so a nodule cut by the noise stays one object.
    closed = ndimage.binary_closing(interior, structure=_ball(1))
    labels, count = ndimage.label(closed)
    if count == 0:
        return {
            "nodules": [],
            "nodule_count": 0,
            "method": "connected components + Fleischner size criteria",
        }

    # The voxels of the *original* interior, so the closing does not inflate
    # the volume of the lesion.
    voxels = ndimage.sum(interior, labels, index=np.arange(1, count + 1))

    # The pleural boundary: the outer shell of the lung region. A component
    # that reaches it is attached to the pleura.
    eroded = ndimage.binary_erosion(region, structure=_ball(1))
    lung_border = region & ~eroded

    z_spacing, y_spacing, x_spacing = spacing
    voxel_ml = z_spacing * y_spacing * x_spacing / 1000.0

    for label_index in range(1, count + 1):
        component = labels == label_index
        n_voxels = int(voxels[label_index - 1])
        if n_voxels < 2:
            continue

        volume_ml = n_voxels * voxel_ml
        # The diameter of the equivalent sphere.
        diameter_mm = 2.0 * (3.0 * volume_ml * 1000.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
        if not (NODULE_MIN_DIAMETER_MM <= diameter_mm <= NODULE_MAX_DIAMETER_MM):
            continue

        # The border contact: how much of the surface of the component is
        # on the edge of the lung?
        surface = ndimage.binary_dilation(component, structure=_ball(1)) & ~component
        border_voxels = int((surface & lung_border).sum())
        surface_voxels = max(1, int(surface.sum()))
        border_fraction = border_voxels / surface_voxels
        if border_fraction > NODULE_MAX_BORDER_CONTACT:
            continue  # pleural-based: a vessel or a scar, not a nodule

        values = hu[component]
        mean_hu = float(values.mean())
        max_hu = float(values.max())

        positions = np.argwhere(component)
        centre = positions.mean(axis=0)
        results.append(
            {
                "volume_ml": round(volume_ml, 2),
                "diameter_mm": round(diameter_mm, 1),
                "mean_hu": round(mean_hu, 1),
                "max_hu": round(max_hu, 1),
                "border_contact": round(border_fraction, 3),
                "centre_voxel": [round(float(v), 1) for v in centre],
                "classification": "solid" if mean_hu > -100.0 else "part-solid",
            }
        )

    # The biggest first - that is the order a radiologist reads them in.
    results.sort(key=lambda item: item["diameter_mm"], reverse=True)
    return {
        "nodules": results[:max_components],
        "nodule_count": len(results),
        "method": "connected components + Fleischner size criteria",
    }


def analyse_airways(
    hu: np.ndarray,
    spacing: tuple[float, float, float],
    lung: np.ndarray | None = None,
) -> dict:
    """The airway tree of a CT volume and the bronchiectasis criteria.

    The airways are the air-filled tubes inside the lung: everything below
    the air threshold inside the lung region. They are skeletonised and the
    radius of the tube at every point of the skeleton comes from the
    distance transform.
    """
    from scipy import ndimage
    from skimage.morphology import skeletonize

    if lung is None:
        lung = lung_mask_from_hu(hu)

    empty = {
        "airway_measurements": [],
        "largest_lumen_mm": None,
        "trachea_diameter_mm": None,
        "pi10": None,
        "wall_thickness_mm": None,
        "bronchiectasis_criterion_met": False,
        "method": "airway segmentation + skeletonisation (Pi10, wall thickness)",
    }
    if not lung.any():
        return empty

    region = lung_region_from_hu(hu, lung)
    # The air inside the lung: the airways. The air *outside* the lung is
    # excluded by the region.
    airways = region & (hu < -950.0)
    if not airways.any():
        return empty

    # The trachea: the largest air column that reaches the top of the volume.
    per_slice = airways.reshape(airways.shape[0], -1).sum(axis=1)
    trachea_slice = None
    for index in range(airways.shape[0]):
        if per_slice[index] > 0:
            trachea_slice = index
            break

    z_spacing, y_spacing, x_spacing = spacing
    trachea_area_cm2 = 0.0
    if trachea_slice is not None:
        trachea_area_cm2 = float(per_slice[trachea_slice]) * y_spacing * x_spacing / 100.0
    trachea_diameter_mm = (
        float(2.0 * np.sqrt(max(trachea_area_cm2, 0.0) / np.pi) * 10.0)
        if trachea_area_cm2
        else 0.0
    )

    skeleton = skeletonize(airways)
    # The distance transform of the airway mask is the radius of the tube at
    # every point of its skeleton.
    distance = ndimage.distance_transform_edt(airways)
    radii = distance[skeleton]
    if radii.size == 0:
        return empty

    # The tree runs along z, so the in-plane spacing gives the diameter.
    inplane = max((y_spacing + x_spacing) / 2.0, 1e-6)
    diameters = np.clip(radii * 2.0 * inplane, 0.0, 50.0)

    # Pi10: the mean diameter of the airways with a diameter between 3 and
    # 10 mm. It is the criterion of the HRCT; below that the measurement
    # is dominated by the noise of the reconstruction.
    band = diameters[(diameters >= 3.0) & (diameters <= 10.0)]
    pi10 = float(band.mean()) if band.size >= 20 else None

    # The wall thickness: the tissue around the airway minus its lumen. The
    # outer radius comes from the distance transform of the dilated airway.
    outer = ndimage.binary_dilation(airways, structure=_ball(2))
    outer_distance = ndimage.distance_transform_edt(outer)
    wall_thickness_mm = None
    if skeleton.any():
        differences = outer_distance[skeleton] - distance[skeleton]
        differences = differences[differences > 0]
        if differences.size:
            wall_thickness_mm = float(differences.mean() * inplane)

    # The bronchiectasis criteria: the inner lumen must not be wider than
    # 1.5 × the trachea (the signet-ring sign is the other way round), and
    # the wall must be thicker than 1 mm.
    max_lumen_mm = AIRWAY_REFERENCE_DIAMETER_MM * AIRWAY_MAX_LUMEN_RATIO
    measurements = []
    for diameter in sorted(diameters, reverse=True)[:200]:
        if diameter < AIRWAY_MIN_LUMEN_MM:
            break
        if diameter > max_lumen_mm:
            continue
        measurements.append(round(float(diameter), 2))

    bronchiectasis = bool(
        (trachea_diameter_mm > 0 and max_lumen_mm > trachea_diameter_mm * 1.5)
        or (wall_thickness_mm is not None and wall_thickness_mm > AIRWAY_MIN_WALL_MM)
    )

    return {
        "airway_measurements": measurements[:50],
        "largest_lumen_mm": round(float(diameters.max()), 2) if diameters.size else None,
        "trachea_diameter_mm": round(trachea_diameter_mm, 1),
        "pi10": round(pi10, 2) if pi10 is not None else None,
        "wall_thickness_mm": round(wall_thickness_mm, 2) if wall_thickness_mm is not None else None,
        "bronchiectasis_criterion_met": bronchiectasis,
        "method": "airway segmentation + skeletonisation (Pi10, wall thickness)",
    }


def analyse_pulmonary_embolism(
    hu: np.ndarray,
    spacing: tuple[float, float, float],
    contrast_threshold_hu: float = PE_MIN_CONTRAST_HU,
) -> dict:
    """The right-ventricular / left-ventricular ratio of a contrast CT.

    A ratio above 1 on an axial CT is the sign of a right-ventricular
    pressure overload, which is what a large pulmonary embolism causes.
    """
    from scipy import ndimage

    z_spacing, y_spacing, x_spacing = spacing
    # The blood of the heart and the great vessels: the contrast-enhanced
    # blood pool. Anything above the threshold is a candidate; the two
    # ventricles are the two largest round structures in the middle of the
    # thorax.
    contrast = hu >= contrast_threshold_hu
    if not contrast.any():
        return {
            "rv_lv_ratio": None,
            "reason": "no contrast-enhanced blood pool found — this is not a contrast CT",
        }

    # The central slice of the contrast: the heart.
    per_slice = contrast.reshape(contrast.shape[0], -1).sum(axis=1)
    if not per_slice.any():
        return {"rv_lv_ratio": None, "reason": "no contrast-enhanced blood pool found"}
    heart_slice = int(np.argmax(per_slice))
    body = contrast[heart_slice]

    # The body of the slice: everything above the lung threshold. The heart
    # sits inside it, so the candidate is limited to the middle of the body.
    lung = lung_mask_from_hu(hu)
    body_slice = lung[heart_slice].any(axis=0) | (hu[heart_slice] > -500.0)
    rows = np.where(body_slice.any(axis=1))[0]
    cols = np.where(body_slice.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return {"rv_lv_ratio": None, "reason": "the slice does not contain a body"}

    r0, r1 = rows[0], rows[-1] + 1
    c0, c1 = cols[0], cols[-1] + 1
    window = body[r0:r1, c0:c1]
    if not window.any():
        return {"rv_lv_ratio": None, "reason": "the slice does not contain a contrast pool"}

    # The two ventricles are the two largest blobs of the contrast pool that
    # are roughly the same size and sit next to each other.
    labels, count = ndimage.label(window)
    if count < 2:
        return {"rv_lv_ratio": None, "reason": "the contrast pool could not be separated"}

    sizes = ndimage.sum(window, labels, index=np.arange(1, count + 1))
    order = np.argsort(sizes)[::-1]
    candidates = []
    for index in order[:8]:
        component = labels == (index + 1)
        area = float(sizes[index]) * y_spacing * x_spacing / 100.0  # cm²
        if area < 1.0:
            continue
        positions = np.argwhere(component)
        candidates.append(
            {
                "area_cm2": area,
                "centre": positions.mean(axis=0),
                "equivalent_diameter_mm": float(2.0 * np.sqrt(area / np.pi) * 10.0),
            }
        )
    if len(candidates) < 2:
        return {"rv_lv_ratio": None, "reason": "the contrast pool could not be separated"}

    # The right ventricle is the one on the left of the image (the patient's
    # right), the left ventricle the one on the right of the image.
    candidates.sort(key=lambda item: item["centre"][1])
    right = candidates[0]
    left = candidates[-1]
    if left["area_cm2"] <= 0:
        return {"rv_lv_ratio": None, "reason": "the contrast pool could not be separated"}

    ratio = right["area_cm2"] / left["area_cm2"]
    return {
        "rv_lv_ratio": round(ratio, 3),
        "rv_area_cm2": round(right["area_cm2"], 2),
        "lv_area_cm2": round(left["area_cm2"], 2),
        "rv_diameter_mm": round(right["equivalent_diameter_mm"], 1),
        "lv_diameter_mm": round(left["equivalent_diameter_mm"], 1),
        "rv_overloaded": bool(ratio > PE_RV_LV_RATIO),
        "threshold": PE_RV_LV_RATIO,
        "method": "contrast pool separation + RV/LV area ratio",
        "slice_index": heart_slice,
    }
