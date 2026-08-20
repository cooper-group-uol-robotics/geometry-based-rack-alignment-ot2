# Notes on the method

The method is written up properly in Chapter 5 of the thesis. These are the
things you only find out from running it.

**The rack reference is extracted once**, outside the OT-2, and reused for the
whole placement. That works because the camera is on the wrist and moves with
the rack. It stops working if the rack slips in the gripper.

**The corner is the leftmost RANSAC inlier**, not a detected corner point,
because the physical corner is rounded and has no single position. The 3 px
inlier threshold sets how far around the curve the fit keeps collecting
support, which is what makes the endpoint repeatable. Both directions hurt:
too tight and the inlier set stops short of the corner, too loose and it
wanders along the curve.

**The translation target is not zero.** The rack corner and the spring are
different physical features, so they do not coincide when the rack is seated.
The target is an offset measured from correctly seated racks. This is what
people get wrong first when retuning.

**Two stages exist because of image scale.** High up there is room to move but
a pixel covers more millimetres. Low down a pixel covers less, so smaller
errors are measurable, but there is no room left for large corrections.

**The spring search region differs between stages** for the same reason. At
the coarse height the field of view includes neighbouring slots and their
springs, so the frame is cropped to the expected target first.

## What still fails

**Reference localisation.** The corner is occasionally one or two pixels off,
which at the close-range height is enough to leave the rack on the slot guide
lip. This is the dominant remaining failure mode and it is a resolution limit,
not a flaw in any particular detector. The learned method in the previous
chapter hit the same wall.

**Slot edge occlusion.** A tall, high-contrast rack in the paired front-row
slot puts its edges in the region where the slot edge is measured, and the fit
locks onto the wrong line. The workflow avoids this by loading each back-row
slot before its paired front-row slot. That is scheduling, not perception.

**Grasp offset.** With SAM-6D pickup, a large lateral offset can push the rack
towards the top of the frame where its bottom edge is clipped or foreshortened.
The reference is then wrong before alignment even starts, which accounts for
most of the gap between the fixed-pose and SAM-6D success rates.
