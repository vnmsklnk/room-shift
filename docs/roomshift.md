# RoomShift

*Instance-level change detection and scene graph updates from paired RGB-D scans*

# 1. Introduction

A chair stood beside a desk during the first scan of a room. On the next visit, the chair is out of sight. A cabinet may be blocking the view, or someone may have moved the chair across the room or taken it away. Each possibility has different consequences for a scene graph. Occlusion alone gives no reason to edit the graph. A move preserves the chair’s identity but may change its neighbors. A removal deletes the node and every relation attached to it.

RoomShift updates an existing scene graph from a pair of RGB-D scans. In our experiments, 3RScan supplies the scans and the instance annotations for the reference visit [1]. The corresponding 3DSSG graph records relations between these instances [2]. The method uses camera poses and calibration for both visits and a global transformation between scans. It requires no instance labels or scene graph for the revisit.

The key decision is whether two local changes belong to the same event. A clear view of the empty space beside the desk rules out occlusion. A chair across the room could be the missing one or a new arrival. RoomShift compares the observed chair with known instances and checks whether its current location was previously empty. A match can explain both changes with a single move.

We evaluate two decisions separately. How often does the system identify the right event and instance? Given a valid change, how accurately can it reconstruct the affected relations? On 110 scan pairs, RoomShift recovers 72.44% of annotated removals, 61.11% of moves and 42.75% of additions. For correctly detected events, the updated relations reach 73.02% micro-F1. We interpret event precision in light of documented gaps in the 3RScan annotations.

# 2. Related Work

## 2.1 From depth differences to object changes

The RIO task asks where a known object appears in a later scan [1]. A successful pose estimate locates the instance, but a failed search leaves its status unresolved. It may have left the room or simply fallen outside the camera’s view. Objects introduced after the first visit have no reference instance to query. RoomShift checks the visibility of the old location and searches newly occupied regions for additions.

Adam et al. propagate depth discrepancies to regions undergoing a common rigid motion [3]. They report that small movements may leave too little evidence and that misalignment can make a static floor appear to change. Their later method propagates changes through 2D masks [4]. Occluded parts such as table legs may receive no mask. RoomShift refines the global alignment and can estimate a new pose directly from local appearance matches even when no proposal covers the whole object. The reference ID then links the vacated region to its destination.

## 2.2 Preserving identity across visits

OASIS-Map associates object masks across sessions using patch correspondences. Its decision rule classifies a matched object as moved when its centroid shifts beyond a threshold [5, Eq. 9]. A chair turning in place can leave that centroid unchanged. RoomShift also tests rotated poses against the reference object, allowing it to represent a change in orientation at the same location.

Rescan fits known objects to the new scan. Halber et al. report that partial scans can keep the correct pose out of the candidate set [6]. Living Scenes takes segmented object point clouds as input [7]. Applying it to an unannotated revisit requires a separate segmentation step. RoomShift generates its own revisit proposals and supplements geometric fits with appearance matches and optical flow.

ReScene4D jointly segments and tracks instances across visits. Similar chairs remain a source of identity errors [8, Fig. 13]. For a graph update, an identity swap would attach new relations to the wrong node. RoomShift assigns chairs to locations jointly. It can leave a chair in place or unmatched, and it can use the best alternative for one chair to resolve a competing claim on another chair’s location.

## 2.3 Partial overlap and unmatched objects

SGAligner uses geometry, attributes, relations and graph structure to align two scene graphs [9]. SG-PGM learns how many node pairs to retain when only part of the room overlaps [10]. Both approaches need a second graph. Building it first introduces a dependency on the quality of revisit segmentation and relation prediction. Even a correct partial alignment leaves the status of unmatched nodes open.

RoomShift can test a reference object directly against revisit depth frames. A depth ray reaching the wall behind a chair indicates that its former location is free. A nearer surface leaves its old location unobserved. RoomShift can retain the original node when coverage is insufficient for a removal decision, without first constructing a revisit graph.

## 2.4 Naming objects and describing changes

Qiu et al. localize changes and generate captions from paired point clouds [11]. Open3DSG supports open-vocabulary object queries and generates relation descriptions within a scene [12]. Neither output by itself specifies which existing node to edit. For example, “a pillow appeared on the armchair” leaves open whether the pillow came from the sofa and which of two armchairs now supports it.

RoomShift preserves the reference name and ID for a relocated pillow and creates a named node for an addition. It selects a specific support instance and predicts spatial relations from a fixed set of 13 predicates in 3DSSG [2]. The fixed vocabulary makes each predicted edge directly comparable with the reference graph.

## 2.5 Updating a scene graph after a change

A 3D Variable Scene Graph records how likely an object is to change position or state [13]. That prior cannot establish which change occurred. SceneGraphFusion combines local predictions as an RGB-D sequence unfolds [14]. Renz et al. integrate earlier classifications and show how errors in those labels can affect later predictions [15]. Reusing a correct category still leaves a separate decision about which spatial relations have become obsolete.

DynamicGSG represents local updates through deletions and insertions [16]. DSG checks uncertain objects from a second viewpoint, then classifies each object as stable, appeared or missing [17]. Neither representation explicitly links a departure and an arrival as a move of the same node. DSG also excludes pairs whose 3D boxes have zero overlap, which rules out some nearby objects separated by a gap.

RoomShift preserves the node when a book moves from a shelf to a table. It updates the book’s support and can add a proximity edge to another book across a small gap. Other books on the table can supply examples of the appropriate support relation. The edge between the table and the floor stays intact.

# 3. Methodology

RoomShift detects instance-level changes between two RGB-D scans of the same room and updates the scene graph. The **reference scan** records the initial configuration. The **revisit scan** captures the room at a later time. The method determines which objects remained in place, moved, disappeared, or were added.

![A book moves from a shelf to a table, a plant disappears, and a lamp appears.](figures/room.svg)

*Figure 1. Scene graph updates in a schematic room. Each node represents an object instance. The book retains its identifier after relocation. RoomShift deletes the plant node and creates a node for the lamp. The shelf and table remain in place.*

The method combines two sources of evidence. Depth measurements indicate whether an object’s original location is visible and whether its surface is still present. Matches across scans indicate whether the same instance appears elsewhere. These tests distinguish a removal from a relocation and a newly added object from one that has moved. When the evidence is inconclusive, RoomShift can retain a reference node without assigning a change event.

The resulting events specify which nodes to add, remove, or update. For each new or relocated object, RoomShift estimates its spatial relations to other objects in the room.

![Overview of registration, object proposals, change detection, and graph updates.](figures/overview.svg)

## 3.1 Scan registration and surface visibility

Both scans provide color images, depth maps, camera poses, and calibration parameters. The reference scan also provides instance identifiers, semantic labels, and object geometry. The 3DSSG scene graph encodes relations between these instances.

RoomShift verifies the role of each scan in `3RScan.json` before reading the reference annotations and graph. It infers the objects present in the revisit scan from RGB-D observations and the available reference data.

![Back-projection of a pixel into the room coordinate system using depth and camera pose.](figures/projection.svg)

*Figure 2. Point cloud reconstruction. Depth locates a surface point along the viewing ray, and the corresponding RGB pixel supplies its color. The camera pose maps the point into room coordinates. Nearby measurements are merged into a single point.*

RoomShift maps the revisit point cloud into the reference coordinate system using the global transformation in `3RScan.json`. It extracts SIFT keypoints from the color images and stores a descriptor and 3D coordinates for each keypoint with valid depth. Matches with similar descriptors and nearby 3D positions refine the rotation and translation of the entire revisit cloud.

![Top views of the reference and revisit point clouds before and after registration.](figures/alignment.png)

*Figure 3. Point clouds in their original coordinate systems (left) and after registration (right). Orange and turquoise denote the reference and revisit scans, respectively. White indicates overlap in the top view. The lowest layer of points is hidden for clarity.*

Once the scans are aligned, RoomShift tests whether each reference surface point is still visible at its original location. For each point, it predicts the pixel coordinates and depth that the point would have in a revisit image if the object had remained stationary. It then compares the predicted depth with the measurement at that pixel.

![Depth agreement, free space, and occlusion along a camera ray.](figures/rays.svg)

*Figure 4. Depth tests at the reference surface (dashed line). A matching depth is consistent with an unchanged surface. A ray that reaches the background provides evidence of free space. A nearer surface occludes the point. Missing depth provides no evidence of free space.*

RoomShift evaluates all revisit depth frames with valid camera poses. A point occluded in one frame may be visible in another. *Coverage* is the fraction of distinct reference surface points that can be assessed in at least one frame. Each point contributes at most once, regardless of how often the camera observes it.

![Union of the reference surface points that can be assessed from two viewpoints.](figures/coverage.svg)

*Figure 5. Coverage across views. Each dot represents the same surface point in all three panels. Turquoise indicates points that can be assessed, and gray indicates the remaining points.*

Observing the background behind the original surface is consistent with relocation or removal. RoomShift searches the rest of the room for the instance to distinguish these outcomes. If coverage is too low, the method rules out removal.

## 3.2 Object proposals and multi-view segmentation

SAM 3 generates object masks in revisit images. Text prompts specify categories, while point prompts allow the model to segment objects whose names are absent from the vocabulary.

For the initial text prompts, RoomShift uniformly samples up to 40 frames and applies the full vocabulary to each frame with a valid camera pose. The vocabulary combines reference categories, excluding fixed structures such as walls and floors, with a general vocabulary. The latter includes `bag` even when the reference scan contains no bags.

A second pass uses up to 80 frames. It retains the eligible reference categories and those additional categories that yielded high-confidence detections in the first pass. For example, if neither bags nor toys occur in the reference scan and only a bag is detected with high confidence, the second pass retains `bag` and drops `toy`. Four broad prompts, including “household item,” are always included. This selection increases viewpoint diversity while limiting the number of categories evaluated per frame.

![Regular grid points and depth-based prompts on a yellow pillow in the revisit image.](figures/seeds.svg)

*Figure 6. Schematic views from the same camera pose. Blue points form a regular grid. Orange points mark the newly observed pillow surface in front of the armchair backrest.*

For point prompts, RoomShift selects up to 76 sharp frames from diverse viewpoints and places a grid of 60 points on each image. It back-projects pixels into 3D and selects points far from the nearest reference surface. It partitions their image projections into cells and samples one point near the cluster center in each sufficiently populated cell.

A point prompt may yield the entire pillow or a fragment of the armchair. To select views for verification, RoomShift identifies revisit points more than 6.5 cm from the nearest reference surface and groups them into 15 cm voxels. Among frames with point-prompted masks, it selects up to 14 views. Each selection maximizes the number of previously uncovered voxels plus 0.16 times the total number of these voxels in the view.

Within each view, RoomShift ranks masks by the fraction of their area that overlaps the projected changes, mask size, and SAM 3 confidence. After suppressing duplicates, it outlines and numbers up to 15 masks per view. Qwen compares these regions with a rendering of the reference scan from the same pose and labels distinct objects that appeared, moved, or rotated. RoomShift also retains the original masks for further analysis.

A separate query addresses cases in which SAM 3 merges the pillow and armchair into one mask. For this query, Qwen sees revisit images without mask overlays. RoomShift selects views independently of the SAM 3 detections. It samples up to 100 frames uniformly and discards frames with invalid poses. Starting with one of the sharpest images, it selects up to 14 views, favoring sharp images whose camera positions and viewing directions differ from those already selected.

For each revisit frame, RoomShift renders the reference color point cloud from the same camera pose. It displays the nearest points at each pixel and marks gaps in gray.

![Reference cloud, projected reference view, and unannotated revisit image.](figures/qwen-input.svg)

*Figure 7. Each input row pairs the reference rendering on the left with the revisit image on the right. A query contains up to two rows. The example shows the first row (`row = 1`).*

The prompt asks Qwen to identify whole objects in the right image that appeared, replaced other objects, or moved to that location. The response specifies the row index, object name, and bounding box in the right image.

`{"changes":[{"row":1,"name":"pillow","box":[467,306,659,532]}]}`

Qwen encodes the upper-left and lower-right corners on a scale from 0 to 1000 along each axis. A horizontal coordinate of 467 corresponds to 46.7% of the image width from the left edge. RoomShift converts the coordinates to the SAM 3 pixel grid and accounts for any rotation used to present the image upright to Qwen.

![Two SAM 3 masks generated from the same Qwen bounding box.](figures/qwen-box.svg)

*Figure 8. The red box is identical in both mask proposals. The turquoise mask covers part of the pillow in the middle panel and the entire pillow on the right.*

For each SAM 3 proposal, RoomShift measures the overlap between its tight bounding rectangle and the Qwen box. It combines this overlap with the SAM 3 score and retains the best mask with the proposed label, here `pillow`, if confidence is sufficient. Otherwise, it discards the box.

To distinguish repeated observations of one object from distinct instances, RoomShift associates masks across views. This comparison includes masks from both text passes, point prompts, and Qwen box prompts.

RoomShift projects the revisit point cloud into each image. It assigns a point to a mask if its projection falls inside the mask and its depth agrees with the measured depth. This test excludes points on the sofa backrest behind a pillow.

![Masks from three views and the corresponding subsets of the shared point cloud.](figures/mask-projections.png)

*Figure 9. Synthetic scene with schematic SAM 3 masks (top) and their projections into a common cloud shown from a fixed viewpoint (bottom). A and B select the left pillow. C selects the right pillow.*

RoomShift retains the largest connected component of each point set and removes duplicate detections within a frame. It initializes a group with a large, high-confidence mask and compares subsequent masks with groups whose 3D bounding boxes intersect the candidate box.

RoomShift measures the fraction of shared point identifiers on the surface visible in both views. An edge hidden in one view therefore does not penalize the match. If the common visible area is small, substantial box overlap and matching labels provide additional evidence.

![Shared points of masks A and B in green and the two resulting 3D boxes.](figures/mask-groups.png)

*Figure 10. A and B share 1,456 points (green). Blue and orange mark the complementary regions. C shares no points with the left pillow and occupies a separate box.*

A match merges the point sets of A and B. An unmatched mask such as C starts a new group. RoomShift removes points that rarely fall inside the group’s masks when visible and fits a 3D box to the remaining points. Specific labels such as `pillow` take precedence over generic labels such as `object`.

As a complementary source of proposals, SpaCeFormer segments individual objects directly in the revisit point cloud without prompts. RoomShift assigns a provisional category to each resulting 3D mask.

![Revisit cloud in original colors and selected SpaCeFormer instance masks.](figures/segments.png)

*Figure 11. Revisit point cloud (left) and a subset of SpaCeFormer masks (right). Yellow and pink identify two distinct pillows. The other points are dimmed.*

RoomShift searches for a labeled mask at the same location. If its 3D bounding box overlaps the SpaCeFormer box sufficiently, RoomShift transfers the label to the SpaCeFormer mask.

In the absence of a local match, RoomShift compares the features that SpaCeFormer extracts for masks in both scans. It obtains the label from the annotated object associated with the matching reference mask.

![SAM 3 and SpaCeFormer boxes shown separately and overlaid.](figures/match-boxes.svg)

*Figure 12. The right panel overlays the SAM 3 box (blue) on the SpaCeFormer box (turquoise). Label transfer preserves the points and boundaries of the SpaCeFormer mask.*

In this example, box overlap in the revisit scan yields the label `pillow` for the yellow instance. Establishing whether the pillow is new or has moved requires an instance correspondence across scans.

## 3.3 Appearance features and motion estimation

To match objects by appearance across scans, RoomShift uniformly samples up to 40 frames from each scan. DINOv2 processes each full image and produces one appearance descriptor per 14 × 14 pixel patch. A landscape image of 700 × 392 pixels yields a grid of 50 × 28 patches.

For each patch center, RoomShift finds the nearest pixel with valid depth. If the pixel is sufficiently close, the method assigns the descriptor to the corresponding 3D point. It averages both coordinates and descriptors within each voxel to obtain a point cloud with local appearance features.

![Revisit cloud in original colors and colored by the first three principal components of DINOv2 features.](figures/dino-pca.png)

*Figure 13. Original colors (left) and a visualization of DINOv2 features (right). For this illustration, the first three principal components of descriptors from 12 virtual views determine the point colors. Similar colors indicate similar features. Inference uses the descriptor vectors extracted from the original frames.*

RoomShift assigns each reference feature point the identifier of the nearest annotated surface if the distance is sufficiently small. A sample consists of the descriptor and its instance identifier. A limit of 450 samples per object prevents large surfaces such as floors from dominating the sample set.

For each revisit feature point, RoomShift retrieves up to nine reference samples with the most similar descriptors, regardless of spatial distance. Each sample votes for its instance identifier with a weight that increases with similarity. Summing the votes for instances of the same category yields a category score.

![Two pillow instances and an armchair cast votes for a single revisit point.](figures/votes.svg)

*Figure 14. Three reference samples contribute to a single prediction. Two distinct instances support the category “pillow.” The identity of the pillow remains unresolved.*

RoomShift groups neighboring 3D points with similar features and a shared high-confidence category. It fits a box to the associated revisit cloud points and evaluates it alongside SAM 3 boxes. Proposals remain separate even when they describe the same pillow. The instance votes contribute to the subsequent evaluation of candidate poses.

To estimate motion from optical flow, RoomShift uniformly samples up to 170 frames per scan. For each revisit image, it seeks a reference image with a similar camera position and viewing direction. It selects up to 48 suitable pairs while preserving viewpoint diversity.

![Reference cameras A, B, and C relative to revisit camera R.](figures/cameras.svg)

*Figure 15. Camera A is closer to R but faces a different direction. B observes the same object as R. C provides a view nearly identical to B.*

RoomShift warps the reference image to compensate for differences in camera orientation. Camera translation can still cause a stationary point to project to different pixels. RAFT estimates pixel displacements for both image orders. RoomShift samples a grid of pixels and checks each forward correspondence by tracing the backward flow.

![Forward and backward optical flow between armchair images and the resulting displacement in 3D.](figures/flow.svg)

*Figure 16. Forward and backward consistency. A pixel pair is rejected if the backward flow (dashed arrow) returns too far from the original pixel.*

RoomShift uses depth and camera pose to recover the 3D position of a matched feature, such as the corner of an armrest, in each scan. The difference between the two positions in room coordinates estimates the displacement of the feature. To correct residual registration error, RoomShift subtracts the median displacement of nearly stationary points from all displacements in each image pair.

Each source point inherits the identifier of the nearest annotated reference object within a distance threshold. RoomShift discards correspondences whose endpoints have dissimilar DINOv2 descriptors.

The identity transformation represents a stationary object. Individual correspondences propose translations applied to all object points. Triplets of correspondences yield rotations and translations that preserve distances between points.

RoomShift selects the transformation that best aligns the two sets of matched object points. If multiple views confirm a translation or rotation, RoomShift fits a 3D box to the transformed points. Weak agreement leaves the motion estimate unresolved.

## 3.4 Object relocation and joint assignment

RoomShift estimates the pose of a reference object, such as armchair 3, from boxes or point matches. For the box-based search, it considers SAM 3 and DINOv2 boxes of similar size to the armchair if the category or appearance also matches. Appearance similarity is the cosine similarity of the mean DINOv2 descriptors of the armchair and candidate group.

RoomShift tests rotations of 0°, 90°, 180°, and 270° about the vertical axis. It also aligns the principal axes of the two clouds in the horizontal plane and tests the opposite orientation by adding 180°. After each rotation, a translation aligns the box centers.

![Top view of the armchair before and after a 90-degree rotation.](figures/appearance.svg)

*Figure 17. In this example, a 90° rotation aligns the blue backrest outline with the revisit points.*

For the point-based search, RoomShift selects points near the annotated surface of armchair 3 and uniformly subsamples large sets. FLANN retrieves similar DINOv2 descriptors in changed regions of the revisit scan without requiring a box.

Random sample consensus (RANSAC) fits a rotation about the vertical axis and a translation to two random correspondences, aligning the segments AB. Each trial tests residual distances over all matches. RoomShift refits the transformation to the inliers.

![Two correspondences define the motion, and two others test it.](figures/fusion.svg)

*Figure 18. Points A and B define the segment alignment. After transformation (blue rings), C agrees with its match and D does not.*

RoomShift scores each candidate pose using weights *a*, *b*, and *c*.

*S = aG + bV + cI + B*

The geometry and color term *G* measures how close each transformed RGB-D point lies to a similarly colored revisit surface, averaged over the object. The appearance term *V* averages the best local DINOv2 similarities after adjustment for distance. The identity term *I* is the mean share of votes for armchair 3 at the proposed location. The bonus *B* reflects category agreement for a box or inlier support for a RANSAC estimate.

Two armchairs with identical upholstery may both have high local appearance scores. If the reference samples split their votes equally between them, each receives an identity score of *I* = 0.5.

RoomShift initially evaluates *S* on a subset of points. For each leading candidate, it computes two independent refinements. One uses color-aware iterative closest point (ICP) registration. The other uses local matches between similar DINOv2 descriptors. It then scores the initial pose and both refinements on the full sample. The terms *G*, *V*, and *I* are recomputed while *B* remains fixed. The pose with the highest score is retained.

Strongly overlapping boxes represent a single location that at most one object can occupy. RoomShift maximizes the sum of assignment scores across objects, allowing each object to remain in place or have no match.

![Joint scores for assigning two armchairs to locations A and B.](figures/competition.svg)

*Figure 19. Both armchairs score highest at A. Assigning A to armchair 3 and B to armchair 2 yields a higher total (1.5 versus 1.2) because armchair 2 also matches B well.*

RoomShift queries Qwen after joint assignment if an object appears to have been removed or its original location shows substantial free space. It checks the vacated region even when a relocation hypothesis exists. It also queries Qwen for unresolved objects when the surrounding 3D points agree across scans but both geometry and DINOv2 features match poorly at the original object location.

The original box defines crops of the reference object and the same region in the revisit scan. Qwen also receives up to two revisit crops of candidate destinations, prioritizing the current assignment and then the highest-scoring alternatives. RoomShift repeats the assignment using Qwen’s response.

If the assignment indicates removal but RAFT provides strong evidence for relocation, RoomShift records a move and uses the box derived from optical flow.

![Reference layout and the RAFT and final predictions for armchairs 2 and 3.](figures/choices.svg)

*Figure 20. The reference floor plan shows side table 9 between the armchairs. RoomShift identifies the relocation of armchair 2 even though RAFT is inconclusive.*

As a further check, RoomShift uses the reference mask of armchair 3 to find the same instance in the revisit scan. Agreement in SpaCeFormer features, color, and dimensions can confirm the assigned location or suggest an alternative.

## 3.5 Removal, addition, and label verification

Without a confirmed relocation, a reference object may still be in place, have been removed, or lie outside the field of view. Depth observations at its original location help distinguish these cases.

Occlusion by furniture and limited camera coverage can prevent the method from assessing much of the original surface. If too few points can be checked in the revisit depth maps, RoomShift excludes the `removed` label.

![Coverage and predictions for a side table, an armchair, and a lamp in one room.](figures/trace.svg)

*Figure 21. Coverage measures the fraction of reference points that can be assessed. Even at 24% coverage, a match elsewhere in the room supports relocation of armchair 2.*

The removal score increases when the camera repeatedly observes the background behind the original surface. A similar instance at the original location or elsewhere in the room reduces the score.

![Side views of the original side table region before and after the change.](figures/side-table.png)

*Figure 22. Side table 9 in the same region of both clouds. Yellow denotes points inside the original box and blue denotes points beneath it. Part of the horizontal surface is absent in the revisit view.*

A gap in a point cloud can result from missing depth measurements. For side table 9, the camera repeatedly observed the background and the search found no confirmed relocation. RoomShift therefore assigned `removed`. Lamp 6 had only 4% coverage and remained in the graph without a change event.

An object at a newly occupied location may be an addition (`added`) or a relocated reference instance (`moved`). To assess prior occupancy in the case of the yellow pillow on the armchair, RoomShift projects the revisit points of the pillow into reference depth frames. A ray that reached the backrest behind the pillow indicates that the space was previously free. Occlusion leaves the prior occupancy unknown.

RoomShift constructs 3D boxes from SAM 3 and SpaCeFormer masks and from clusters of points with similar DINOv2 descriptors. Additional boxes enclose connected regions of new geometry, defined by neighboring revisit points with no nearby surface in the reference cloud.

RoomShift excludes boxes that overlap substantially with those of objects already classified as moved. It favors candidates observed from multiple viewpoints in previously free space, retains the highest-scoring proposals, and removes duplicates.

For each retained box, Qwen compares one reference view with two revisit views. It assesses whether the box encloses a distinct object or part of a larger piece of furniture and whether the object previously occupied that location. Evidence of a newly visible object raises the addition score, although relocation remains possible.

![Revisit cloud and SpaCeFormer mask of the yellow pillow.](figures/pillow-mask.png)

*Figure 23. The revisit cloud (left) and the 3D pillow mask extracted by SpaCeFormer (right).*

The SpaCeFormer mask carries the provisional label `pillow`. A correspondence with a specific reference pillow reduces the addition score. When an addition and a relocation compete for one location, RoomShift compares their scores. If the addition scores higher, the method penalizes relocation to that location when it repeats the search.

For the yellow pillow, the SAM 3 and SpaCeFormer boxes overlap substantially. Most of the occupied space was previously free, and the search found no matching reference instance. RoomShift records a single `added` event.

Relocated objects retain their reference labels. For each addition, RoomShift projects the eight corners of the final 3D box into revisit images. It selects up to three distinct viewpoints in which the box is clearly visible and the measured depth agrees with the object position.

![Revisit frames 39, 76, and 24 with red boxes around the yellow pillow.](figures/pillow.jpg)

*Figure 24. Frames 39, 76, and 24 show the same addition. The red boxes include parts of the armchair and side table, but the yellow pillow is visible in all three views.*

The provisional label associated with an `added` event serves as a hint. It may originate from a SAM 3 text prompt, a Qwen response, or a label assigned to a SpaCeFormer mask.

Qwen receives the provisional label, up to two full images, and an enlarged crop from the first image. It proposes a short English name. Text normalization removes color terms and other modifiers. In this example, the normalized response matches `pillow`, which completes verification.

![Decision rule for obtaining an independent label from Qwen and selecting the final name.](figures/naming.svg)

If the labels differ, Qwen receives all selected full images without a hint. RoomShift adopts a replacement if both responses support it. Otherwise, it retains the initial label. Agreement across multiple proposal groups can override this decision. Only the best-overlapping proposal in each group contributes a vote, preventing duplicates from increasing that group’s influence.

## 3.6 Scene graph updates

A `removed` event deletes the node and all incident edges. A `moved` event updates the 3D box while preserving the node identifier and label. An `added` event creates a node with a new identifier, the verified label, and the revisit box.

RoomShift preserves all reference edges between unchanged nodes. For added and relocated objects, it estimates support, directional relations, and proximity to other objects.

For each added or relocated object, Qwen receives its label and two revisit views. The example below illustrates how the method handles an incorrect support label.

![First view of the pillow in the orange box.](figures/graph-pillow-a.png) ![Second view of the same pillow.](figures/graph-pillow-b.png)

*Figure 25. Two revisit views supplied to Qwen. The orange box identifies the same pillow in each view.*

The prompt asks Qwen to identify what directly supports the pillow, returning the support category in `name` and the contact relation in `state`. The fallback values are `unknown` and `unsure`, respectively.

Qwen returned `{"name":"sofa","state":"lying on"}`. It classified the armchair as a sofa, whereas the reference graph labels the support as `armchair`.

For each nearby surface, RoomShift finds the nearest surface point to each of nine samples on the bottom face of the pillow box. Smaller distances increase the contact score. The score also accounts for overlap area and vertical separation. Agreement with Qwen and examples of pillows on the same support in the reference scan increase the score. RoomShift selects the highest-scoring support.

![Pillow above the armchair, enlarged vertical gap, and nine sampling points in a top view.](figures/graph-support-3d.png)

*Figure 26. The pillow is raised for illustration. Green indicates the projection of the box base onto the seat.*

The 3DSSG vocabulary contains 40 relations. For edges involving changed objects, RoomShift predicts eight support or attachment relations and five directional or proximity relations.

To classify contact, RoomShift finds reference objects of the same category on the selected support and uses their most frequent relation to that support. If there are no examples, it uses the relation proposed by Qwen when the predicted support category agrees with the graph. Otherwise, it applies the defaults below.

| Relation | Interpretation | Basis for selection |
| --- | --- | --- |
| `standing on` | Upright on a surface | Reference examples, Qwen, or the default for a floor support |
| `lying on` | Resting flat on a surface | Reference examples, Qwen, or the default for flat objects |
| `supported by` | General support | Reference examples, Qwen, or the default for nonflat objects on supports other than the floor |
| `hanging on` | Suspended from a support | Reference examples or Qwen |
| `attached to` | Fastened to a support | Reference examples or Qwen |
| `leaning against` | Resting against a support | Reference examples or Qwen |
| `standing in` | Upright within a container | Reference examples or Qwen |
| `lying in` | Lying within a container | Reference examples or Qwen |

Geometry informs support selection for all eight relations. The default for flat objects takes precedence over the floor rule. For example, a book on the floor receives `lying on` by default.

The remaining 27 relations fall into three groups and are excluded from predictions for changed objects.

- **Position and composition.** `inside`, `hanging in`, `connected to`, `part of`, `belonging to`, `build in`, `cover`.
- **Similarity.** `same as`, `same symmetry as`, `same color`, `same material`, `same texture`, `same shape`, `same state`, `same object type`.
- **Comparison.** `bigger than`, `smaller than`, `higher than`, `lower than`, `messier than`, `cleaner than`, `fuller than`, `more closed`, `more open`, `brighter than`, `darker than`, `more comfortable than`.

To estimate direction and proximity, RoomShift considers pairs of objects that share a support. Qwen’s assessment contributes to the choice of support. At least one object must be new or relocated. Floors, walls, and ceilings are excluded from the pair.

RoomShift evaluates each relation using both the 3D boxes of the graph nodes and the boxes of visible surfaces in the revisit cloud. The geometric score is a weighted mean of the two estimates.

| Relation of A to B | Interpretation | Evidence for a higher geometric score |
| --- | --- | --- |
| `left` | A is left of B | Both X bounds of A are smaller than those of B |
| `right` | A is right of B | Both X bounds of A are larger |
| `front` | A is in front of B | Both Y bounds of A are smaller, with a correction for Z |
| `behind` | A is behind B | Both Y bounds of A are larger, with a correction for Z |
| `close by` | A is near B | Small gaps or overlap between projected intervals |

For `left`, RoomShift multiplies the scores for the left and right boundary comparisons and penalizes large gaps. For `front` and `behind`, Y determines direction. Confidence increases when both Z bounds of one box exceed the corresponding bounds of the other.

The `close by` relation permits a small gap on each axis. Overlap increases the score. RoomShift multiplies the scores along X, Y, and Z, so a large gap on any axis sharply reduces the result.

![Top views of a small horizontal gap and overlapping box corners, followed by a side view of a vertical gap.](figures/graph-near.svg)

*Figure 27. The box corners overlap in the middle panel even though the objects do not touch. The side view on the right shows vertical separation.*

For a pair of objects A and B, RoomShift weights the geometric score *g* by the shared support confidence *p* and the visibility factors *v* for both objects.

*R*(*A*, *B*) = *g*(*A*, *B*) × *p*(*A*, *B*) × *v*(*A*) × *v*(*B*)

To estimate shared support, RoomShift multiplies the support scores for A and B for each candidate surface. The largest product gives *p*. Horizontal separation incurs a penalty if the shared support is the floor and either object is new.

For unchanged objects, the visibility factor increases with the fraction of the reference surface confirmed by revisit points and depth maps. For added and relocated objects, the visibility factor is one.

If the score exceeds the threshold for the relation and pair, RoomShift inserts inverse edges (`left` and `right`, or `front` and `behind`) or symmetric `close by` edges.

# 4. Experiments

## 4.1 Choice of metrics

**Recall is the primary measure of change detection.** It gives the fraction of eligible annotated events that RoomShift recovers. We compute it separately for moves, removals and additions. Each object counts once, so a large sofa and a small pillow contribute equally within their event type.

In *Objects Can Move*, Adam et al. report recall over changed voxels and document changes missing from the annotations [3, pp. 12–14]. In *Has Anything Changed?*, they explicitly choose recall at a specified intersection over union (IoU) as their main object discovery metric because the annotations are incomplete [4, Sec. 4]. We use their 0.25 IoU threshold for 3D boxes and add an identity check for moves. Finding a chair at the right location with the wrong reference ID would update a different node.

**Precision is a complementary measure.** It gives the fraction of proposed edits that the annotations confirm. Recall alone gives no indication of how many extra edits a detector proposes. We report precision at the thresholds used by the detector, alongside recall for each event type. OASIS-Map also reports both measures for object association [5, Table III]. Adam et al. instead supplement recall with average precision (AP) for comparisons across methods [4, Table 1]. AP summarizes a precision–recall curve and differs from precision at one operating point.

For example, suppose a detector finds all four annotated moves and one real move missing from the labels. The evaluator records four matches out of four annotated moves (100% recall) and four matches out of five predictions (80% precision). The extra prediction lowers measured precision even though the move took place.

**Names and edges.** We measure naming accuracy among correctly detected additions with a known name. This isolates category choice from localization. For relations we use the subject, predicate and object triplets of 3DSSG [2, Sec. 6.1]. The benchmark ranks triplets. RoomShift outputs a set of edges, so we use micro-F1 to balance missing and extra edges. We pool counts over pairs and score only edges touching added or moved objects to exclude credit for copying unchanged relations.

## 4.2 Validation protocol

We evaluated all 110 pairs from 47 rooms in the 3RScan validation split [3, 4]. We replayed detection and graph prediction on saved RGB-D measurements, retaining recorded names. All runs succeeded and all pairs had ground truth (GT).

**Eligible events.** A move requires an unambiguous one-to-one correspondence and either a center displacement above 15 cm or a rotation above 20° after accounting for symmetry. For a removal or addition, the object ID must occur in only one scan. At least half of its vertices must be observable in the other scan. A depth measurement within 5 cm of a vertex or behind it establishes visibility. The evaluator also excludes known correspondences, ambiguous identities and flagged removals or deformations from addition candidates.

**Matching.** The evaluator jointly assigns predicted move and addition boxes to all valid revisit boxes, including static objects. Boxes are axis-aligned in reference coordinates. A one-to-one assignment maximizes the number of matches with 3D IoU > 0.25, then their total IoU. An addition must match a GT addition. A move must match both the GT destination and the reference ID. A removal requires the correct reference ID.

We pool true positives (TP), false positives (FP) and false negatives (FN) across pairs to compute recall TP / (TP + FN) and precision TP / (TP + FP). Every prediction counts, including duplicates, invalid entries and predictions on pairs with no GT event of that type. We save the named predictions before generating GT events and both graph outputs before generating GT edges.

## 4.3 Event detection and naming

*Table 1. Object events across 110 pairs. Each row pools the counts for one event type.*

| Event | GT | Predictions | TP | FP | FN | Recall | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| moved | 162 | 936 | 99 | 837 | 63 | 61.11% | 10.58% |
| removed | 283 | 983 | 205 | 778 | 78 | 72.44% | 20.85% |
| added | 131 | 547 | 56 | 491 | 75 | 42.75% | 10.24% |

A fixed Qwen3.8-27B-FP8 judge compares only the two names, accepting synonyms and meaningful everyday categories. All 56 matched additions had GT names. The judge accepted 37 predictions (66.07%).

## 4.4 Published results on 3RScan

**Finding changed objects.** Adam et al. compare depth maps rendered from the same viewpoints in both scans. Their SAM method uses image masks to spread evidence of change across each object, then groups connected 3D regions labeled as changed [4, Secs. 3–4]. Their earlier geometric method matches 3D points across scans and estimates how groups of points moved, without requiring object IDs. The authors evaluate those motion estimates separately [3, Appendix A].

*Table 2. Changed-object discovery on 3RScan [4, Table 1]. The suffix gives the 3D IoU threshold.*

| Method | Recall@0.25 | Recall@0.50 | AP@0.25 |
| --- | --- | --- | --- |
| Geometric constraint | 61.83% | 42.54% | 12.16% |
| SAM on depth images | 64.80% | 44.24% | 14.04% |
| SAM on color images | 65.70% | 43.30% | 12.94% |

Suppose chair 7 moves from a desk to a window. For Recall@0.25 in Table 2, a detection at the window counts if its box overlaps the annotated chair with IoU above 0.25. The evaluator does not ask which chair came from the desk or whether it moved or was newly added. The 65.70% recall for SAM on color images covers all change types on the same 110 scan pairs used here [4, Table 1].

RoomShift starts with a labeled inventory, which simplifies the search. Its move criterion is stricter. The prediction must link reference ID 7 to the box by the window and label the event `moved`. Reporting a removal at the desk and an addition by the window misses the move. RoomShift recovered 61.11% of annotated moves under this rule.

**Tracking a moved object versus detecting a move.** ReScene4D pairs scans in random order and receives no instance labels. For a moved chair, it must predict the correct class, track the same chair and produce a 3D mask in each scan. Both masks must pass the IoU threshold [8, Secs. 4–5]. Localization is easier for RoomShift. It receives a fixed, annotated reference and only needs a 3D box with IoU > 0.25 in the revisit.

RoomShift additionally requires the correct reference ID and an explicit `moved` prediction. ReScene4D uses the annotated change type to group tracking results, so tracking the chair correctly earns credit without declaring a move. With the Concerto feature encoder, ReScene4D reports 48.6% temporal mean recall for rigidly moved objects and 21.7% for additions and removals combined [8, Supplement, Table 6]. These scores cannot be compared directly with the separate event recalls in Table 1.

## 4.5 Scene graph results

We run the same graph predictor with the same thresholds under two input conditions. **Matched** supplies only true-positive detector events, retaining predicted boxes and names and confirmed removals. **Oracle** supplies all GT events with their boxes, names and removed IDs. In each case, the added and moved objects in the input determine which edges enter the evaluation.

We evaluate 13 relation types against the revisit graph from 3DSSG. A correct edge must match the subject instance, relation and object instance in that order. An unmatched endpoint makes a predicted edge a false positive. We pool counts over pairs and compute micro-F1 as 2TP / (2TP + FP + FN). An edge between an added and a moved object appears in both breakdowns and counts once overall.

*Table 3. Directed edges incident to changed objects under each input condition.*

| Input | Targets | TP | FP | FN | Precision | Recall | Micro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matched | all | 1264 | 400 | 534 | 75.96% | 70.30% | 73.02% |
| Matched | added | 239 | 136 | 149 | 63.73% | 61.60% | 62.65% |
| Matched | moved | 1026 | 267 | 388 | 79.35% | 72.56% | 75.80% |
| Oracle | all | 2008 | 632 | 879 | 76.06% | 69.55% | 72.66% |
| Oracle | added | 312 | 313 | 361 | 49.92% | 46.36% | 48.07% |
| Oracle | moved | 1705 | 344 | 546 | 83.21% | 75.74% | 79.30% |

*Table 4. F1 by relation. Each group gives the number of GT edges, then F1 overall and for edges involving added or moved objects. N/A denotes a zero denominator.*

| Relation | Matched edges | Matched F1 | Matched F1 · added | Matched F1 · moved | Oracle edges | Oracle F1 | Oracle F1 · added | Oracle F1 · moved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| standing on | 97 | 89.13% | 41.67% | 95.71% | 139 | 83.94% | 43.33% | 95.45% |
| lying on | 19 | 61.54% | 33.33% | 68.29% | 45 | 73.08% | 31.58% | 81.40% |
| supported by | 14 | 66.67% | 0.00% | 93.33% | 21 | 74.29% | 22.22% | 92.31% |
| hanging on | 2 | 0.00% | 0.00% | 0.00% | 5 | 50.00% | 0.00% | 66.67% |
| leaning against | 2 | 50.00% | N/A | 50.00% | 2 | 40.00% | N/A | 40.00% |
| standing in | 0 | N/A | N/A | N/A | 1 | 0.00% | N/A | 0.00% |
| lying in | 2 | 0.00% | N/A | 0.00% | 3 | 0.00% | 0.00% | 0.00% |
| attached to | 0 | 0.00% | N/A | 0.00% | 9 | 13.33% | 18.18% | 0.00% |
| left | 497 | 80.50% | 68.84% | 83.71% | 749 | 80.35% | 58.01% | 86.55% |
| right | 497 | 80.50% | 68.84% | 83.71% | 749 | 80.35% | 58.01% | 86.55% |
| front | 208 | 51.30% | 61.11% | 47.31% | 372 | 52.31% | 31.79% | 57.82% |
| behind | 208 | 51.30% | 61.11% | 47.31% | 372 | 52.31% | 31.79% | 57.82% |
| close by | 252 | 74.07% | 48.65% | 78.64% | 420 | 75.18% | 42.35% | 82.35% |

Direction and proximity dominate the pooled score. Together they account for 2,662 of the 2,887 GT edges under Oracle. The two most frequent relations, `left` and `right`, each reach 80.35% F1. The corresponding scores for `front` and `behind` are 52.31%. For rare relations, a few edges can determine the entire score. For example, Oracle includes just two instances of `leaning against`.

## 4.6 Discussion

**Event recovery.** RoomShift recovered 205 of 283 removals (72.44%), 99 of 162 moves (61.11%) and 56 of 131 additions (42.75%). These events require different evidence. A removal identifies a known reference instance. A move also localizes that instance in the revisit. An addition requires discovering an object without a corresponding reference node. Of the 56 localized additions, 37 received an accepted name (66.07%). Across all 131 annotated additions, 28.24% were both localized and correctly named.

**What precision measures on 3RScan.** Event precision ranges from 10.24% to 20.85% against the available labels. Adam et al. found at least one unrecorded change in six of ten randomly sampled rescans, including a moved couch [3, p. 14, Fig. 5]. This observation concerns the proportion of rescans with omissions. It gives no estimate of the fraction of individual events missing from the labels. Their follow-up study discusses the effect on precision-based metrics [4, pp. 6–7].

Oh et al. added labels for small objects whose changes were visible in RGB images but absent from the coarse 3D segmentation [5, p. 5]. Our evaluation uses no such additional labels. Unmatched predictions can reflect omissions, events outside the motion or visibility criteria, incorrect identities or localization errors. The counts in Table 1 do not distinguish these cases, so we report precision as measured.

**Relations after a move or addition.** Relations involving relocated objects reached 75.80% micro-F1 with matched detector events and 79.30% with all GT events. The corresponding scores for additions were 62.65% and 48.07%. For example, the score for `standing on` under Oracle was 95.45% for moved objects and 43.33% for additions.

The two overall scores cover different sets of objects. Matched evaluates 1,798 GT edges incident to correctly detected objects (73.02% micro-F1). Oracle evaluates 2,887 GT edges with annotated events, boxes and names (72.66% micro-F1). Both scores describe relation prediction conditional on the supplied events. A separate evaluation with all proposed edits would measure the combined effect of detection and graph updates.

# 5. Conclusion

RoomShift turns paired RGB-D observations into edits to an existing scene graph. It uses visibility at the old location and evidence of identity elsewhere to distinguish removal from relocation. Preserving the identity of a moved object lets the system revise its spatial relations while retaining links between unchanged neighbors.

Across 110 pairs, RoomShift recovered 72.44% of annotated removals, 61.11% of moves and 42.75% of additions. Given correctly detected events, the updated relations reached 73.02% micro-F1. The next step is to independently annotate changes in a sample of scan pairs and rescore the same predictions. This would quantify how missing labels affect precision and provide a basis for evaluating the graph after all proposed edits.

# References

[1] J. Wald, A. Avetisyan, N. Navab, F. Tombari and M. Nießner. [RIO: 3D Object Instance Re-Localization in Changing Indoor Environments](https://arxiv.org/abs/1908.06109). ICCV, 2019.

[2] J. Wald, H. Dhamo, N. Navab and F. Tombari. [Learning 3D Semantic Scene Graphs from 3D Indoor Reconstructions](https://arxiv.org/abs/2004.03967). CVPR, 2020.

[3] A. Adam, T. Sattler, K. Karantzalos and T. Pajdla. [Objects Can Move: 3D Change Detection by Geometric Transformation Consistency](https://arxiv.org/pdf/2208.09870#page=14). ECCV, 2022.

[4] A. Adam, K. Karantzalos, L. Grammatikopoulos and T. Sattler. [Has Anything Changed? 3D Change Detection by 2D Segmentation Masks](https://arxiv.org/pdf/2312.01148#page=6). arXiv:2312.01148, 2023.

[5] H. Oh, Y. Tao, N. Chebrolu and M. Fallon. [OASIS-Map: Object-Level Change Detection in Multi-Session Mapping using Semantic Correspondence Matching](https://arxiv.org/pdf/2607.14899#page=5). arXiv:2607.14899, 2026.

[6] M. Halber, Y. Shi, K. Xu and T. Funkhouser. [Rescan: Inductive Instance Segmentation for Indoor RGBD Scans](https://arxiv.org/abs/1909.11268). ICCV, 2019.

[7] L. Zhu, S. Huang, K. Schindler and I. Armeni. [Living Scenes: Multi-object Relocalization and Reconstruction in Changing 3D Environments](https://arxiv.org/abs/2312.09138). CVPR, 2024.

[8] E. Steiner, J. Zheng, H. Howard-Jenkins, C. Xie and I. Armeni. [ReScene4D: Temporally Consistent Semantic Instance Segmentation of Evolving Indoor 3D Scenes](https://arxiv.org/abs/2601.11508v2). CVPR, 2026.

[9] S. Deb Sarkar, O. Miksik, M. Pollefeys, D. Barath and I. Armeni. [SGAligner: 3D Scene Alignment with Scene Graphs](https://arxiv.org/abs/2304.14880). ICCV, 2023.

[10] Y. Xie, A. Pagani and D. Stricker. [SG-PGM: Partial Graph Matching Network with Semantic Geometric Fusion for 3D Scene Graph Alignment and Its Downstream Tasks](https://arxiv.org/abs/2403.19474). CVPR, 2024.

[11] Y. Qiu, S. Yamamoto, R. Yamada, R. Suzuki, H. Kataoka, K. Iwata and Y. Satoh. [3D Change Localization and Captioning from Dynamic Scans of Indoor Scenes](https://openaccess.thecvf.com/content/WACV2023/papers/Qiu_3D_Change_Localization_and_Captioning_From_Dynamic_Scans_of_Indoor_WACV_2023_paper.pdf). WACV, 2023.

[12] S. Koch, N. Vaskevicius, M. Colosi, P. Hermosilla and T. Ropinski. [Open3DSG: Open-Vocabulary 3D Scene Graphs from Point Clouds with Queryable Objects and Open-Set Relationships](https://arxiv.org/abs/2402.12259). CVPR, 2024.

[13] S. Looper, J. Rodriguez-Puigvert, R. Siegwart, C. Cadena and L. Schmid. [3D VSG: Long-term Semantic Scene Change Prediction through 3D Variable Scene Graphs](https://arxiv.org/abs/2209.07896). ICRA, 2023.

[14] S.-C. Wu, J. Wald, K. Tateno, N. Navab and F. Tombari. [SceneGraphFusion: Incremental 3D Scene Graph Prediction from RGB-D Sequences](https://arxiv.org/abs/2103.14898). CVPR, 2021.

[15] M. Renz, F. Igelbrink and M. Atzmueller. [Integrating Prior Observations for Incremental 3D Scene Graph Prediction](https://arxiv.org/abs/2509.11895). ICMLA, 2025.

[16] L. Ge, X. Zhu, Z. Yang and X. Li. [DynamicGSG: Dynamic 3D Gaussian Scene Graphs for Environment Adaptation](https://arxiv.org/abs/2502.15309). IROS, 2025.

[17] M. Liao, C. Ye, J. Fei and W. Lin. [DSG: Dynamic 3D Scene Graph Construction for Embodied Agents in Changing Indoor Environments](https://arxiv.org/abs/2609.00619). arXiv:2609.00619, 2026.
