"""Contour detection and connected component analysis."""
import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class Region:
    x: int
    y: int
    width: int
    height: int
    area: int
    centroid_x: float
    centroid_y: float


def detect_contours(binary: np.ndarray, min_area: int = 50) -> list[Region]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        M = cv2.moments(c)
        cx = M["m10"] / M["m00"] if M["m00"] > 0 else x + w / 2
        cy = M["m01"] / M["m00"] if M["m00"] > 0 else y + h / 2
        regions.append(Region(x=x, y=y, width=w, height=h, area=int(area), centroid_x=cx, centroid_y=cy))
    return regions


def connected_components(binary: np.ndarray, min_area: int = 50) -> list[Region]:
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    regions = []
    for i in range(1, num):  # skip background (label 0)
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[i]
        regions.append(Region(x=x, y=y, width=w, height=h, area=int(area), centroid_x=cx, centroid_y=cy))
    return regions


def draw_bounding_boxes(img: np.ndarray, regions: list[Region], color: tuple = (0, 0, 255), thickness: int = 2) -> np.ndarray:
    out = img.copy()
    if len(out.shape) == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    for r in regions:
        cv2.rectangle(out, (r.x, r.y), (r.x + r.width, r.y + r.height), color, thickness)
    return out
