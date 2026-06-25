
#ifndef MAPPOINT_H
    #define MAPPOINT_H
    
    #include "myslam/common_include.h"
    #include <opencv2/core.hpp>
    
    namespace myslam
    {
        
    class Frame;
    
    // 一次观测记录：哪个关键帧在相机系下看到了这个 3D 点
    struct Observation {
        unsigned long frame_id;     // 关键帧 id
        Vector3d       pos_cam;     // 相机系下的 3D 观测（深度图原始值）
        Vector2d       pixel;       // 像素坐标 ← 新增
    };
    
    class MapPoint
    {
    public:
        typedef shared_ptr<MapPoint> Ptr;
        unsigned long      id_;             // ID
        Vector3d    pos_;                   // Position in world
        Vector3d    norm_;                  // Normal of viewing direction 
        cv::Mat      descriptor_;           // Descriptor for matching 
        int         observed_times_;        // being observed by feature matching algo.
        int         correct_times_;         // being an inliner in pose estimation
        vector<Observation> observations_;  // ← 新增：被哪些关键帧观测过
        
        MapPoint();
        MapPoint( long id, Vector3d position, Vector3d norm );
        
        // factory function
        static MapPoint::Ptr createMapPoint();
    };
    }
    
    #endif // MAPPOINT_H
