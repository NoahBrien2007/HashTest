"""
Module for detecting and recognizing Magic: the Gathering cards from an image.
author: Timo Ikonen
email: timo.ikonen (at) iki.fi
"""

import glob
import os
import cProfile
import pstats
import io
import pickle
import argparse
from copy import deepcopy
from itertools import product
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from shapely.geometry import LineString
from shapely.geometry.polygon import Polygon
from shapely.affinity import scale
from scipy.ndimage import rotate
from PIL import Image as PILImage

import imagehash
import cv2


def order_polygon_points(x, y):
    """
    Orders polygon points into a counterclockwise order.
    x_p, y_p are the x and y coordinates of the polygon points.
    """
    angle = np.arctan2(y - np.average(y), x - np.average(x))
    ind = np.argsort(angle)
    return (x[ind], y[ind])


def four_point_transform(image, poly):
    """
    A perspective transform for a quadrilateral polygon.
    """
    pts = np.zeros((4, 2))
    pts[:, 0] = np.asarray(poly.exterior.coords)[:-1, 0]
    pts[:, 1] = np.asarray(poly.exterior.coords)[:-1, 1]

    rect = np.zeros((4, 2))
    (rect[:, 0], rect[:, 1]) = order_polygon_points(pts[:, 0], pts[:, 1])

    width_a = np.sqrt(((rect[1, 0] - rect[0, 0]) ** 2) +
                      ((rect[1, 1] - rect[0, 1]) ** 2))
    width_b = np.sqrt(((rect[3, 0] - rect[2, 0]) ** 2) +
                      ((rect[3, 1] - rect[2, 1]) ** 2))
    max_width = max(int(width_a), int(width_b))

    height_a = np.sqrt(((rect[0, 0] - rect[3, 0]) ** 2) +
                       ((rect[0, 1] - rect[3, 1]) ** 2))
    height_b = np.sqrt(((rect[1, 0] - rect[2, 0]) ** 2) +
                       ((rect[1, 1] - rect[2, 1]) ** 2))
    max_height = max(int(height_a), int(height_b))

    rect = np.array([
        [rect[0, 0], rect[0, 1]],
        [rect[1, 0], rect[1, 1]],
        [rect[2, 0], rect[2, 1]],
        [rect[3, 0], rect[3, 1]]], dtype="float32")

    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]], dtype="float32")

    transform = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, transform, (max_width, max_height))

    return warped


def line_intersection(x, y):
    """
    Calculates the intersection point of two lines.
    """
    slope_0 = (x[0] - x[1]) * (y[2] - y[3])
    slope_2 = (y[0] - y[1]) * (x[2] - x[3])
    if slope_0 == slope_2:
        xis = np.nan
        yis = np.nan
    else:
        xy_01 = x[0] * y[1] - y[0] * x[1]
        xy_23 = x[2] * y[3] - y[2] * x[3]
        denom = slope_0 - slope_2

        xis = (xy_01 * (x[2] - x[3]) - (x[0] - x[1]) * xy_23) / denom
        yis = (xy_01 * (y[2] - y[3]) - (y[0] - y[1]) * xy_23) / denom

    return (xis, yis)


def simplify_polygon(in_poly, length_cutoff=0.15, maxiter=None, segment_to_remove=None):
    """
    Removes segments from a (convex) polygon.
    """
    x_in = np.asarray(in_poly.exterior.coords)[:-1, 0]
    y_in = np.asarray(in_poly.exterior.coords)[:-1, 1]
    len_poly = len(x_in)
    niter = 0
    if segment_to_remove is not None:
        maxiter = 1
    while len_poly > 4:
        d_in = np.sqrt(np.ediff1d(x_in, to_end=x_in[0] - x_in[-1]) ** 2. +
                       np.ediff1d(y_in, to_end=y_in[0] - y_in[-1]) ** 2.)
        d_tot = np.sum(d_in)
        if segment_to_remove is not None:
            k = segment_to_remove
        else:
            k = np.argmin(d_in)
        if d_in[k] < length_cutoff * d_tot:
            ind = generate_point_indices(k - 1, k + 1, len_poly)
            (xis, yis) = line_intersection(x_in[ind], y_in[ind])
            x_in[k] = xis
            y_in[k] = yis
            x_in = np.delete(x_in, (k + 1) % len_poly)
            y_in = np.delete(y_in, (k + 1) % len_poly)
            len_poly = len(x_in)
            niter += 1
            if (maxiter is not None) and (niter >= maxiter):
                break
        else:
            break

    out_poly = Polygon([[ix, iy] for (ix, iy) in zip(x_in, y_in)])
    return out_poly


def generate_point_indices(index_1, index_2, max_len):
    return np.array([index_1 % max_len,
                     (index_1 + 1) % max_len,
                     index_2 % max_len,
                     (index_2 + 1) % max_len])


def generate_quad_corners(indices, x, y):
    (i, j, k, l) = indices

    def gpi(index_1, index_2):
        return generate_point_indices(index_1, index_2, len(x))

    xis = np.empty(4)
    yis = np.empty(4)
    xis.fill(np.nan)
    yis.fill(np.nan)

    if j <= i or k <= j or l <= k:
        pass
    else:
        (xis[0], yis[0]) = line_intersection(x[gpi(i, j)], y[gpi(i, j)])
        (xis[1], yis[1]) = line_intersection(x[gpi(j, k)], y[gpi(j, k)])
        (xis[2], yis[2]) = line_intersection(x[gpi(k, l)], y[gpi(k, l)])
        (xis[3], yis[3]) = line_intersection(x[gpi(l, i)], y[gpi(l, i)])

    return (xis, yis)


def generate_quad_candidates(in_poly):
    (x_s, y_s) = order_polygon_points(
        np.asarray(in_poly.exterior.coords)[:-1, 0],
        np.asarray(in_poly.exterior.coords)[:-1, 1])
    x_s_ave = np.average(x_s)
    y_s_ave = np.average(y_s)
    x_shrunk = x_s_ave + 0.9999 * (x_s - x_s_ave)
    y_shrunk = y_s_ave + 0.9999 * (y_s - y_s_ave)
    shrunk_poly = Polygon([[x, y] for (x, y) in zip(x_shrunk, y_shrunk)])
    quads = []
    len_poly = len(x_s)

    for indices in product(range(len_poly), repeat=4):
        (xis, yis) = generate_quad_corners(indices, x_s, y_s)
        if (np.sum(np.isnan(xis)) + np.sum(np.isnan(yis))) > 0:
            pass
        else:
            (xis, yis) = order_polygon_points(xis, yis)
            enclose = True
            quad = Polygon([(xis[0], yis[0]),
                            (xis[1], yis[1]),
                            (xis[2], yis[2]),
                            (xis[3], yis[3])])
            if not quad.contains(shrunk_poly):
                enclose = False
            if enclose:
                quads.append(quad)
    return quads


def get_bounding_quad(hull_poly):
    simple_poly = simplify_polygon(hull_poly)
    bounding_quads = generate_quad_candidates(simple_poly)
    bquad_areas = np.zeros(len(bounding_quads))
    for iquad, bquad in enumerate(bounding_quads):
        bquad_areas[iquad] = bquad.area
    min_area_quad = bounding_quads[np.argmin(bquad_areas)]
    return min_area_quad


def quad_corner_diff(hull_poly, bquad_poly, region_size=0.9):
    bquad_corners = np.zeros((4, 2))
    bquad_corners[:, 0] = np.asarray(bquad_poly.exterior.coords)[:-1, 0]
    bquad_corners[:, 1] = np.asarray(bquad_poly.exterior.coords)[:-1, 1]

    interior_points = np.zeros((4, 2))
    interior_points[:, 0] = np.average(bquad_corners[:, 0]) + \
                            region_size * (bquad_corners[:, 0] - np.average(bquad_corners[:, 0]))
    interior_points[:, 1] = np.average(bquad_corners[:, 1]) + \
                            region_size * (bquad_corners[:, 1] - np.average(bquad_corners[:, 1]))

    p0_x = interior_points[:, 0] + (bquad_corners[:, 1] - np.average(bquad_corners[:, 1]))
    p1_x = interior_points[:, 0] - (bquad_corners[:, 1] - np.average(bquad_corners[:, 1]))
    p0_y = interior_points[:, 1] - (bquad_corners[:, 0] - np.average(bquad_corners[:, 0]))
    p1_y = interior_points[:, 1] + (bquad_corners[:, 0] - np.average(bquad_corners[:, 0]))

    corner_area_polys = []
    for i in range(len(interior_points[:, 0])):
        bline = LineString([(p0_x[i], p0_y[i]), (p1_x[i], p1_y[i])])
        corner_area_polys.append(Polygon(
            [bquad_poly.intersection(bline).coords[0],
             bquad_poly.intersection(bline).coords[1],
             (bquad_corners[i, 0], bquad_corners[i, 1])]))

    hull_corner_area = 0
    quad_corner_area = 0
    for capoly in corner_area_polys:
        quad_corner_area += capoly.area
        hull_corner_area += capoly.intersection(hull_poly).area

    return 1. - hull_corner_area / quad_corner_area


def convex_hull_polygon(contour):
    hull = cv2.convexHull(contour)
    points = hull[:, 0, :]
    phull = Polygon(points)
    return phull


def polygon_form_factor(poly):
    d_0 = np.amin(np.sqrt(np.sum(np.diff(np.asarray(poly.exterior.coords),
                                         axis=0) ** 2., axis=1)))
    return poly.area / (poly.length * d_0)


def characterize_card_contour(card_contour, max_segment_area, image_area):
    phull = convex_hull_polygon(card_contour)
    if (phull.area < 0.1 * max_segment_area or
            phull.area < image_area / 1000.):
        continue_segmentation = False
        is_card_candidate = False
        bounding_poly = None
        crop_factor = 1.
    else:
        continue_segmentation = True
        bounding_poly = get_bounding_quad(phull)
        qc_diff = quad_corner_diff(phull, bounding_poly)
        crop_factor = min(1., (1. - qc_diff * 22. / 100.))
        is_card_candidate = bool(
            0.1 * max_segment_area < bounding_poly.area <
            image_area * 0.99 and
            qc_diff < 0.35 and
            0.25 < polygon_form_factor(bounding_poly) < 0.33)

    return (continue_segmentation, is_card_candidate, bounding_poly, crop_factor)


#
# CLASSES
#

@dataclass
class CardCandidate:
    image: np.ndarray
    bounding_quad: Polygon
    image_area_fraction: float
    is_recognized: bool = False
    recognition_score: float = 0.
    is_fragment: bool = False
    name: str = 'unknown'

    def contains(self, other):
        return bool(other.bounding_quad.within(self.bounding_quad) and
                    other.name == self.name)


class ReferenceImage:
    def __init__(self, name, original_image, clahe, phash=None):
        self.name = name
        self.original = original_image
        self.clahe = clahe
        self.adjusted = None
        self.phash = phash

        if self.original is not None:
            self.histogram_adjust()
            self.calculate_phash()

    def calculate_phash(self):
        self.phash = imagehash.phash(
            PILImage.fromarray(np.uint8(255 * cv2.cvtColor(
                self.adjusted, cv2.COLOR_BGR2RGB))),
            hash_size=32)

    def histogram_adjust(self):
        lab = cv2.cvtColor(self.original, cv2.COLOR_BGR2LAB)
        lightness, redness, yellowness = cv2.split(lab)
        corrected_lightness = self.clahe.apply(lightness)
        limg = cv2.merge((corrected_lightness, redness, yellowness))
        self.adjusted = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


class TestImage:
    def __init__(self, name, original_image, clahe):
        self.name = name
        self.original = original_image
        self.clahe = clahe
        self.adjusted = None
        self.phash = None
        self.visual = False
        self.histogram_adjust()

        self.candidate_list = []
        # Store debug snapshots: list of {'title': str, 'img': np.array}
        self.debug_snapshots = []

    def histogram_adjust(self):
        lab = cv2.cvtColor(self.original, cv2.COLOR_BGR2LAB)
        lightness, redness, yellowness = cv2.split(lab)
        corrected_lightness = self.clahe.apply(lightness)
        limg = cv2.merge((corrected_lightness, redness, yellowness))
        self.adjusted = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    def add_debug_snapshot(self, title, image):
        """Helper to safely add a debug image snapshot."""
        if image is not None:
            # Ensure we store a copy so subsequent drawing doesn't affect it
            self.debug_snapshots.append({'title': title, 'img': image.copy()})

    def mark_fragments(self):
        for (candidate, other_candidate) in product(self.candidate_list, repeat=2):
            if candidate.is_fragment or other_candidate.is_fragment:
                continue
            if ((candidate.is_recognized or other_candidate.is_recognized) and
                    candidate is not other_candidate):
                i_area = candidate.bounding_quad.intersection(
                    other_candidate.bounding_quad).area
                min_area = min(candidate.bounding_quad.area,
                               other_candidate.bounding_quad.area)
                if i_area > 0.5 * min_area:
                    if (candidate.is_recognized and other_candidate.is_recognized):
                        if (candidate.recognition_score < other_candidate.recognition_score):
                            candidate.is_fragment = True
                        else:
                            other_candidate.is_fragment = True
                    else:
                        if candidate.is_recognized:
                            other_candidate.is_fragment = True
                        else:
                            candidate.is_fragment = True

    def plot_image_with_recognized(self, output_path=None, visual=False):
        plt.figure()
        plt.imshow(cv2.cvtColor(self.original, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        for candidate in self.candidate_list:
            if not candidate.is_fragment:
                full_image = self.adjusted
                bquad_corners = np.empty((4, 2))
                bquad_corners[:, 0] = np.asarray(
                    candidate.bounding_quad.exterior.coords)[:-1, 0]
                bquad_corners[:, 1] = np.asarray(
                    candidate.bounding_quad.exterior.coords)[:-1, 1]

                plt.plot(np.append(bquad_corners[:, 0], bquad_corners[0, 0]),
                         np.append(bquad_corners[:, 1], bquad_corners[0, 1]), 'g-')
                bounding_poly = Polygon([[x, y] for (x, y) in
                                         zip(bquad_corners[:, 0], bquad_corners[:, 1])])
                fntsze = int(6 * bounding_poly.length / full_image.shape[1])
                bbox_color = 'white' if candidate.is_recognized else 'red'

                # If not recognized, show "Scanning..." or something similar
                label_text = candidate.name.capitalize() if candidate.is_recognized else "Detecting..."

                plt.text(np.average(bquad_corners[:, 0]),
                         np.average(bquad_corners[:, 1]),
                         label_text,
                         horizontalalignment='center',
                         fontsize=fntsze,
                         bbox=dict(facecolor=bbox_color, alpha=0.7))

        if output_path is not None:
            plt.savefig(output_path + '/MTG_card_recognition_results_' +
                        str(self.name.split('.jpg')[0]) + '.jpg', dpi=600)
        if visual:
            plt.show()

        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
        plt.close()
        buf.seek(0)
        img_bytes = buf.getvalue()
        buf.close()
        return img_bytes

    def print_recognized(self):
        recognized_list = self.return_recognized()
        print('Recognized cards (' + str(len(recognized_list)) + ' cards):')
        for card in recognized_list:
            print(card.name + '  - with score ' + str(card.recognition_score))

    def return_recognized(self):
        recognized_list = []
        for candidate in self.candidate_list:
            if candidate.is_recognized and not candidate.is_fragment:
                recognized_list.append(candidate)
        return recognized_list

    def discard_unrecognized_candidates(self):
        recognized_list = deepcopy(self.return_recognized())
        self.candidate_list.clear()
        self.candidate_list = recognized_list

    def may_contain_more_cards(self):
        recognized_list = self.return_recognized()
        if not recognized_list:
            return True
        tot_area = 0.
        min_area = 1.
        for card in recognized_list:
            tot_area += card.image_area_fraction
            if card.image_area_fraction < min_area:
                min_area = card.image_area_fraction
        return bool(tot_area + 1.5 * min_area < 1.)


class MagicCardDetector:
    def __init__(self, output_path=None):
        self.output_path = output_path
        self.reference_images = []
        self.test_images = []
        self.verbose = False
        self.visual = False
        self.hash_separation_thr = 4.
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def export_reference_data(self, path):
        hlist = []
        for image in self.reference_images:
            hlist.append(ReferenceImage(image.name, None, None, image.phash))
        with open(path, 'wb') as fhandle:
            pickle.dump(hlist, fhandle)

    def read_prehashed_reference_data(self, path):
        print('Reading prehashed data from ' + str(path))
        with open(path, 'rb') as filename:
            hashed_list = pickle.load(filename)
        for ref_im in hashed_list:
            self.reference_images.append(
                ReferenceImage(ref_im.name, None, self.clahe, ref_im.phash))
        print('Done.')

    def calculate_reference_hashes(self, path):
        print('Reading images from ' + str(path))
        filenames = glob.glob(os.path.join(path, '*.jpg'))
        hlist = []
        for filename in filenames:
            try:
                img = cv2.imread(filename)
                img_name = os.path.basename(filename)
                image = ReferenceImage(img_name, img, self.clahe)
                if image.phash is None:
                    raise ValueError('Hash calculation failed.')
                image.original = None
                image.clahe = None
                image.adjusted = None
                hlist.append(image)
            except Exception as e:
                print('Error processing image ' + str(img_name) + ': ' + str(e))
        return hlist

    def read_and_adjust_test_images(self, path):
        maxsize = 1000
        filenames = glob.glob(os.path.join(path, '*.jpg'))
        for filename in filenames:
            img = cv2.imread(filename)
            if min(img.shape[0], img.shape[1]) > maxsize:
                scalef = maxsize / min(img.shape[0], img.shape[1])
                img = cv2.resize(img, (int(img.shape[1] * scalef), int(img.shape[0] * scalef)),
                                 interpolation=cv2.INTER_AREA)
            img_name = os.path.basename(filename)
            self.test_images.append(TestImage(img_name, img, self.clahe))

    def contour_image_gray(self, full_image, thresholding='adaptive'):
        """
        Grayscale transform, thresholding, countouring.
        Returns (contours, threshold_image)
        """
        gray = cv2.cvtColor(full_image, cv2.COLOR_BGR2GRAY)
        if thresholding == 'adaptive':
            fltr_size = 1 + 2 * (min(full_image.shape[0], full_image.shape[1]) // 20)
            thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, fltr_size, 10)
        else:
            _, thresh = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(np.uint8(thresh), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        return contours, thresh

    def contour_image_rgb(self, full_image):
        """
        Returns (contours, debug_image)
        """
        blue, green, red = cv2.split(full_image)
        blue = self.clahe.apply(blue)
        green = self.clahe.apply(green)
        red = self.clahe.apply(red)
        _, thr_b = cv2.threshold(blue, 110, 255, cv2.THRESH_BINARY)
        _, thr_g = cv2.threshold(green, 110, 255, cv2.THRESH_BINARY)
        _, thr_r = cv2.threshold(red, 110, 255, cv2.THRESH_BINARY)
        contours_b, _ = cv2.findContours(np.uint8(thr_b), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours_g, _ = cv2.findContours(np.uint8(thr_g), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours_r, _ = cv2.findContours(np.uint8(thr_r), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours_b + contours_g + contours_r

        # Combine channels for a visual debug image
        debug_img = cv2.merge((thr_b, thr_g, thr_r))
        return contours, debug_img

    def contour_image(self, full_image, mode='gray'):
        """
        Wrapper. Returns (contours_sorted, debug_image)
        """
        if mode == 'gray':
            contours, debug_img = self.contour_image_gray(full_image, thresholding='simple')
        elif mode == 'adaptive':
            contours, debug_img = self.contour_image_gray(full_image, thresholding='adaptive')
        elif mode == 'rgb':
            contours, debug_img = self.contour_image_rgb(full_image)
        elif mode == 'all':
            # This mode is tricky for debug image return, just defaulting to gray
            contours_a, _ = self.contour_image_gray(full_image, thresholding='simple')
            contours_b, debug_img = self.contour_image_gray(full_image, thresholding='adaptive')
            contours_c, _ = self.contour_image_rgb(full_image)
            contours = contours_a + contours_b + contours_c
        else:
            raise ValueError('Unknown segmentation mode.')

        contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)
        return contours_sorted, debug_img

    def segment_image(self, test_image, contouring_mode='gray'):
        """
        Segments the given image into card candidates.
        Saves debug snapshots to test_image.debug_snapshots.
        """
        full_image = test_image.adjusted.copy()
        image_area = full_image.shape[0] * full_image.shape[1]
        max_segment_area = 0.01

        contours, debug_thresh = self.contour_image(full_image, mode=contouring_mode)

        # --- SNAPSHOT: Threshold / Pre-process ---
        test_image.add_debug_snapshot(f"{contouring_mode.capitalize()} Threshold", debug_thresh)

        # --- SNAPSHOT: All Contours ---
        contour_debug = full_image.copy()
        cv2.drawContours(contour_debug, contours, -1, (0, 255, 0), 2)
        test_image.add_debug_snapshot(f"Contours Found ({len(contours)})", contour_debug)

        candidate_count = 0
        for card_contour in contours:
            try:
                (continue_segmentation, is_card_candidate, bounding_poly, crop_factor) = \
                    characterize_card_contour(card_contour, max_segment_area, image_area)
            except NotImplementedError:
                (continue_segmentation, is_card_candidate, bounding_poly, crop_factor) = (True, False, None, 1.)

            if not continue_segmentation:
                break

            if is_card_candidate:
                if max_segment_area < 0.1:
                    max_segment_area = bounding_poly.area

                # Perform the warp
                warped = four_point_transform(full_image,
                                              scale(bounding_poly,
                                                    xfact=crop_factor,
                                                    yfact=crop_factor,
                                                    origin='centroid'))

                test_image.candidate_list.append(
                    CardCandidate(warped, bounding_poly, bounding_poly.area / image_area))

                # --- SNAPSHOT: Candidate Segment ---
                candidate_count += 1
                test_image.add_debug_snapshot(f"Candidate #{candidate_count}", warped)

                if self.verbose:
                    print(f'Segmented candidate {candidate_count}')

    def phash_diff(self, phash_im):
        diff = np.zeros(len(self.reference_images))
        for i, ref_im in enumerate(self.reference_images):
            diff[i] = phash_im - ref_im.phash
        return diff

    def phash_compare(self, im_seg):
        card_name = 'unknown'
        is_recognized = False
        recognition_score = 0.
        rotations = np.array([0., 90., 180., 270.])

        d_0_dist = np.zeros(len(rotations))
        d_0 = np.zeros((len(self.reference_images), len(rotations)))
        for j, rot in enumerate(rotations):
            if not -1.e-5 < rot < 1.e-5:
                phash_im = imagehash.phash(
                    PILImage.fromarray(np.uint8(255 * cv2.cvtColor(
                        rotate(im_seg, rot), cv2.COLOR_BGR2RGB))),
                    hash_size=32)
            else:
                phash_im = imagehash.phash(
                    PILImage.fromarray(np.uint8(255 * cv2.cvtColor(
                        im_seg, cv2.COLOR_BGR2RGB))),
                    hash_size=32)
            d_0[:, j] = self.phash_diff(phash_im)
            d_0_ = d_0[d_0[:, j] > np.amin(d_0[:, j]), j]
            if len(d_0_) == 0: continue

            d_0_ave = np.average(d_0_)
            d_0_std = np.std(d_0_)
            if d_0_std == 0: d_0_std = 1  # Avoid div zero

            d_0_dist[j] = (d_0_ave - np.amin(d_0[:, j])) / d_0_std

            if (d_0_dist[j] > self.hash_separation_thr and np.argmax(d_0_dist) == j):
                card_name = self.reference_images[np.argmin(d_0[:, j])].name.split('.jpg')[0]
                is_recognized = True
                recognition_score = d_0_dist[j] / self.hash_separation_thr
                break
        return (is_recognized, recognition_score, card_name)

    def recognize_segment(self, image_segment):
        return self.phash_compare(image_segment)

    def run_recognition(self, image_index=None):
        if image_index is None:
            image_index = range(len(self.test_images))
        elif not isinstance(image_index, list):
            image_index = [image_index]
        for i in image_index:
            test_image = self.test_images[i]
            print('Accessing image ' + test_image.name)
            alg_list = ['adaptive', 'rgb']

            for alg in alg_list:
                self.recognize_cards_in_image(test_image, alg)
                test_image.discard_unrecognized_candidates()
                if (not test_image.may_contain_more_cards() or
                        len(test_image.return_recognized()) > 5):
                    break
            test_image.plot_image_with_recognized(self.output_path, self.visual)
            test_image.print_recognized()

    def process_image_data(self, image_cv2, image_name="uploaded_image"):
        """
        Processes a single OpenCV image.
        Returns: (original_image_bytes, annotated_image_bytes, debug_snapshots, warped_card_bytes)
        """
        print(f"\n--- Processing Web Request Image: {image_name} ---")
        if image_cv2 is None:
            return None, None, [], None

        maxsize = 1000
        img_h, img_w = image_cv2.shape[:2]
        if min(img_h, img_w) > maxsize:
            scalef = maxsize / min(img_h, img_w)
            image_cv2 = cv2.resize(image_cv2,
                                   (int(img_w * scalef), int(img_h * scalef)),
                                   interpolation=cv2.INTER_AREA)

        temp_test_image = TestImage(image_name, image_cv2, self.clahe)
        temp_test_image.visual = False

        # We will try just one robust algorithm for the web demo speed
        alg_list = ['adaptive']

        for alg in alg_list:
            self.recognize_cards_in_image(temp_test_image, alg)

            if len(temp_test_image.candidate_list) > 0:
                break

        print(f'Web Output: Generating image bytes for {image_name}...')
        annotated_image_bytes = temp_test_image.plot_image_with_recognized()

        is_success, buffer = cv2.imencode(".png", temp_test_image.original)
        original_image_bytes = buffer.tobytes() if is_success else None

        # Process debug snapshots
        processed_snapshots = []
        for snapshot in temp_test_image.debug_snapshots:
            is_ok, snap_buf = cv2.imencode(".png", snapshot['img'])
            if is_ok:
                processed_snapshots.append({'title': snapshot['title'], 'bytes': snap_buf.tobytes()})

        # --- EXTRACT WARPED CARD (CROP) ---
        warped_card_bytes = None
        best_candidate = None

        # 1. Try to find the highest scoring recognized card
        recognized_cards = temp_test_image.return_recognized()
        if recognized_cards:
            recognized_cards.sort(key=lambda x: x.recognition_score, reverse=True)
            best_candidate = recognized_cards[0]
        # 2. If no recognition, find the largest segment candidate
        elif temp_test_image.candidate_list:
            temp_test_image.candidate_list.sort(key=lambda x: x.image_area_fraction, reverse=True)
            best_candidate = temp_test_image.candidate_list[0]

        if best_candidate is not None:
            is_ok, w_buf = cv2.imencode(".png", best_candidate.image)
            if is_ok:
                warped_card_bytes = w_buf.tobytes()

        return original_image_bytes, annotated_image_bytes, processed_snapshots, warped_card_bytes

    def recognize_cards_in_image(self, test_image, contouring_mode):
        print('Segmentating card candidates out of the image...')
        test_image.candidate_list.clear()
        self.segment_image(test_image, contouring_mode=contouring_mode)

        print(f'Done. Found {len(test_image.candidate_list)} candidates. Recognizing...')

        for i_cand, candidate in enumerate(test_image.candidate_list):
            im_seg = candidate.image
            for other_candidate in test_image.candidate_list:
                if (other_candidate.is_recognized and not other_candidate.is_fragment):
                    if other_candidate.contains(candidate):
                        candidate.is_fragment = True
            if not candidate.is_fragment:
                (candidate.is_recognized,
                 candidate.recognition_score,
                 candidate.name) = self.recognize_segment(im_seg)

        test_image.mark_fragments()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_path', help='path containing the images')
    parser.add_argument('output_path', help='output path')
    parser.add_argument('--phash', default='phash_data/alpha_reference_phash.dat', help='reference file')
    parser.add_argument('--visual', default=False, action='store_true')
    parser.add_argument('--verbose', default=False, action='store_true')
    args = parser.parse_args()

    output_path = args.output_path.rstrip('/')
    if not os.path.exists(output_path):
        os.mkdir(output_path)

    card_detector = MagicCardDetector(output_path)
    card_detector.visual = args.visual
    card_detector.verbose = args.verbose
    card_detector.read_prehashed_reference_data(args.phash)
    card_detector.read_and_adjust_test_images(args.input_path)
    card_detector.run_recognition()


if __name__ == "__main__":
    main()