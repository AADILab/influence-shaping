# To plot learning curves for oceans paper

## oceans_edits

### 2 Underwater Vehicles w. legend
python tools/plot/single_comparison.py results/2026_05_06/19_oceans_edits/double_lane/ --window 2500 --fitness --legend-order oceans --legend-loc "lower right" --dpi 300 --marker-outline --xticklabels 0 20K 40K 60K 80K 100K --ylabel "POIs Captured" --title "2 Underwater, 12 Surface Vehicles, 4 POIs" --num-markers 6 -o /nfs/stak/users/gonzaeve/influence-shaping/outfigs/2026_05_06/19_oceans_edits/double_lane/comparison.w2500.legend.png

### 2 Underwater Vehicles w/out legend
python tools/plot/single_comparison.py results/2026_05_06/19_oceans_edits/double_lane/ --window 2500 --fitness --legend-order oceans --legend-loc "lower right" --dpi 300 --marker-outline --xticklabels 0 20K 40K 60K 80K 100K --ylabel "POIs Captured" --title "2 Underwater, 12 Surface Vehicles, 4 POIs" --num-markers 6 -o /nfs/stak/users/gonzaeve/influence-shaping/outfigs/2026_05_06/19_oceans_edits/double_lane/comparison.w2500.png --no-legend

### 1 Underwater Vehicle w. legend
python tools/plot/single_comparison.py results/2026_05_06/19_oceans_edits/single_lane_2_pois/ --window 500 --fitness --legend-order oceans --legend-loc "lower right" --dpi 300 --marker-outline --xticklabels 0 5K 10K 15K 20K --ylabel "POIs Captured" --title "1 Underwater, 6 Surface Vehicles, 2 POIs" --num-markers 6 -o /nfs/stak/users/gonzaeve/influence-shaping/outfigs/2026_05_06/19_oceans_edits/single_lane_2_pois/comparison.w500.legend.png --yticks 0 0.5 1.0 1.5 2.0

### 1 Underwater Vehicle w/out legend
python tools/plot/single_comparison.py results/2026_05_06/19_oceans_edits/single_lane_2_pois/ --window 500 --fitness --legend-order oceans --legend-loc "lower right" --dpi 300 --marker-outline --xticklabels 0 5K 10K 15K 20K --ylabel "POIs Captured" --title "1 Underwater, 6 Surface Vehicles, 2 POIs" --num-markers 6 -o /nfs/stak/users/gonzaeve/influence-shaping/outfigs/2026_05_06/19_oceans_edits/single_lane_2_pois/comparison.w500.png --no-legend --yticks 0 0.5 1.0 1.5 2.0

## oceans_v1 results

### 1 underwater vehicle

python tools/plot/single_comparison.py results/2026_05_06/20_oceans_v1/single_lane_2_pois/ --window 500 --fitness --legend-order oceans --legend-loc "lower right" --dpi 300 --marker-outline --xticklabels 0 5K 10K 15K 20K --ylabel "POIs Captured" --title "1 Underwater, 6 Surface Vehicles, 2 POIs" --num-markers 6 -o /nfs/stak/users/gonzaeve/influence-shaping/outfigs/2026_05_06/20_oceans_v1/single_lane_2_pois/comparison.w500.legend.png --yticks 0 0.5 1.0 1.5 2.0

### 2 underwater vehicles

python tools/plot/single_comparison.py results/2026_05_06/20_oceans_v1/double_lane/ --window 2500 --fitness --legend-order oceans --legend-loc "lower right" --dpi 300 --marker-outline --xticklabels 0 20K 40K 60K 80K 100K --ylabel "POIs Captured" --title "2 Underwater, 12 Surface Vehicles, 4 POIs" --num-markers 6 -o /nfs/stak/users/gonzaeve/influence-shaping/outfigs/2026_05_06/20_oceans_v1/double_lane/comparison.w2500.png --no-legend
