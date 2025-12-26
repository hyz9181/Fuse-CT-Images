#!/usr/bin/env python
# fuse_ct_fix.py -----------------------------------------------------------
import sys, SimpleITK as sitk, numpy as np
from tqdm import tqdm


def rigid_register(fixed, moving):
    """
    6‑DoF rigid registration (Mattes MI + gradient descent).
    Disable if scans were acquired in one session and already line up.
    """
    init = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(50)
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0, minStep=1e-4, numberOfIterations=200
    )
    R.SetInterpolator(sitk.sitkLinear)
    R.SetInitialTransform(init, inPlace=False)
    return R.Execute(fixed, moving)            # returns the final transform


def resample_to_ref(moving, reference, transform=None, interp=sitk.sitkBSpline):
    """
    Resample MOVING onto REFERENCE's grid (size, spacing, origin, direction).
    If 'transform' is None, identity is used (no registration).
    """
    if transform is None:
        transform = sitk.Transform(3, sitk.sitkIdentity)
    return sitk.Resample(
        moving, reference, transform, interp, 0.0, moving.GetPixelID()
    )


def fuse(stacks, weights=None):
    if weights is None:
        weights = [1.0] * len(stacks)
    acc     = sitk.Cast(stacks[0], sitk.sitkFloat32) * 0
    w_total = acc * 0
    for img, w in zip(stacks, weights):
        acc     = acc + sitk.Cast(img, sitk.sitkFloat32) * w
        w_total = w_total + w
    fused = acc / w_total
    return sitk.Cast(fused, stacks[0].GetPixelID())


def main():
    if len(sys.argv) != 5:
        sys.exit("Usage: fuse_ct_fix.py axial coronal sagittal output")
    paths = sys.argv[1:4]
    out   = sys.argv[4]

    # ---------- 1. load reference (first) volume ----------
    ref = sitk.DICOMOrient(sitk.ReadImage(paths[0]), "LPS")

    # For this example we *also* upsample the reference to 512³ isotropic
    # so every output is 512³.  You only need this once.
    orig_size   = np.array(ref.GetSize(),   float)
    orig_spacing= np.array(ref.GetSpacing(),float)
    fov         = orig_size * orig_spacing
    iso_spacing = fov / 512                 # longest dimension becomes 512 voxels
    ref_iso = sitk.Resample(
        ref,
        (512, 512, 512),
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkBSpline,
        ref.GetOrigin(),
        tuple(iso_spacing),
        ref.GetDirection(),
        0,
        ref.GetPixelID(),
    )

    stacks = [ref_iso]                      # first stack done

    # ---------- 2. process remaining volumes ----------
    for p in tqdm(paths[1:], desc="Align & resample"):
        moving = sitk.DICOMOrient(sitk.ReadImage(p), "LPS")

        # a) OPTIONAL registration – comment out if not needed
        tx = rigid_register(ref_iso, moving)

        # b) resample onto the *reference isotropic grid*
        aligned = resample_to_ref(moving, ref_iso, tx)
        stacks.append(aligned)

    # ---------- 3. fuse ----------
    fused = fuse(stacks)
    sitk.WriteImage(fused, out)
    print("✔  Saved →", out)


if __name__ == "__main__":
    main()
# -------------------------------------------------------------------------