import matplotlib.pyplot as plt
import cv2 # or use PIL to load

# 1. Load your images
img1 = cv2.imread('frame_003_rgb.png')
img2 = cv2.imread('frame_003_gt_depth.png')
img3 = cv2.imread('frame_003_pred_depth.png')

# 2. Create the layout
fig = plt.figure(figsize=(10, 10))
ax1 = plt.subplot2grid((2, 2), (0, 0), colspan=2) # Top row, spans 2 columns
ax2 = plt.subplot2grid((2, 2), (1, 0))            # Bottom left
ax3 = plt.subplot2grid((2, 2), (1, 1))            # Bottom right

# 3. Display images (convert BGR to RGB for cv2)
ax1.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
ax2.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
ax3.imshow(cv2.cvtColor(img3, cv2.COLOR_BGR2RGB))

# 4. Remove axes and save
for ax in [ax1, ax2, ax3]:
    ax.axis('off')

plt.tight_layout()
plt.savefig('grid_output.png', bbox_inches='tight')
