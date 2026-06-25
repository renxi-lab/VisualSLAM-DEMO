/*
 * <one line to give the program's name and a brief idea of what it does.>
 * Copyright (C) 2016  <copyright holder> <email>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <iomanip>

#include "myslam/config.h"
#include "myslam/visual_odometry.h"
// ★ 后端优化所需 include
#include "myslam/g2o_types.h"
#include <g2o/core/sparse_optimizer.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/optimization_algorithm_levenberg.h>
#include <g2o/core/robust_kernel_impl.h>
#include <g2o/solvers/dense/linear_solver_dense.h>
#include <g2o/types/slam3d/vertex_pointxyz.h>
#include <g2o/types/sba/types_six_dof_expmap.h>

namespace myslam
{

VisualOdometry::VisualOdometry() :
    state_ ( INITIALIZING ), ref_ ( nullptr ), curr_ ( nullptr ), map_ ( new Map ), num_lost_ ( 0 ), num_inliers_ ( 0 )
{
    num_of_features_    = Config::get<int> ( "number_of_features" );
    scale_factor_       = Config::get<double> ( "scale_factor" );
    level_pyramid_      = Config::get<int> ( "level_pyramid" );
    match_ratio_        = Config::get<float> ( "match_ratio" );
    max_num_lost_       = Config::get<float> ( "max_num_lost" );
    min_inliers_        = Config::get<int> ( "min_inliers" );
    key_frame_min_rot   = Config::get<double> ( "keyframe_rotation" );
    key_frame_min_trans = Config::get<double> ( "keyframe_translation" );
    // ★ 新增：读 local BA 窗口大小
    local_ba_window_size_ = Config::get<int> ( "local_ba_window_size" );
    orb_ = cv::ORB::create ( num_of_features_, scale_factor_, level_pyramid_ );
}

VisualOdometry::~VisualOdometry()
{

}

bool VisualOdometry::addFrame ( Frame::Ptr frame )
{
    switch ( state_ )
    {
    case INITIALIZING:
    {
        state_ = OK;
        curr_ = ref_ = frame;
        ref_keyframe_ = frame;                    // ★ 初始化
        map_->insertKeyFrame ( frame );
        extractKeyPoints();
        computeDescriptors();
        setRef3DPoints();
        createMapPoints();                        // ★ 首帧也创建地图点
        break;
    }
    case OK:
    {
        curr_ = frame;
        extractKeyPoints();
        computeDescriptors();
        featureMatching();
        poseEstimationPnP();
        matchMapPoints();                         // ★ 与全局地图点匹配
        if ( checkEstimatedPose() == true )
        {
            curr_->T_c_w_ = T_c_r_estimated_ * ref_->T_c_w_;
            // ref_keyframe_ = ref_;                 // ★ 记录上一关键帧引用
            ref_ = curr_;
            setRef3DPoints();
            num_lost_ = 0;
            if ( checkKeyFrame() == true )
            {
                ref_keyframe_ = curr_;  // ★ 仅在插入关键帧时更新
                addKeyFrame();
            }
        }
        else
        {
            num_lost_++;
            if ( num_lost_ > max_num_lost_ )
            {
                state_ = LOST;
            }
            return false;
        }
        break;
    }
    case LOST:
    {
        cout<<"vo has lost."<<endl;
        break;
    }
    }

    return true;
}

// ──────────────────────────────────────────────
// 前端：特征提取 / 帧间匹配 / PnP（不改动）
// ──────────────────────────────────────────────

void VisualOdometry::extractKeyPoints()
{
    orb_->detect ( curr_->color_, keypoints_curr_ );
}

void VisualOdometry::computeDescriptors()
{
    orb_->compute ( curr_->color_, keypoints_curr_, descriptors_curr_ );
}

void VisualOdometry::featureMatching()
{
    vector<cv::DMatch> matches;
    cv::BFMatcher matcher ( cv::NORM_HAMMING );
    matcher.match ( descriptors_ref_, descriptors_curr_, matches );
    float min_dis = std::min_element (
                        matches.begin(), matches.end(),
                        [] ( const cv::DMatch& m1, const cv::DMatch& m2 )
    {
        return m1.distance < m2.distance;
    } )->distance;

    feature_matches_.clear();
    for ( cv::DMatch& m : matches )
    {
        if ( m.distance < max<float> ( min_dis*match_ratio_, 30.0 ) )
        {
            feature_matches_.push_back(m);
        }
    }
    cout<<"good matches: "<<feature_matches_.size()<<endl;
}

void VisualOdometry::setRef3DPoints()
{
    pts_3d_ref_.clear();
    descriptors_ref_ = Mat();
    for ( size_t i=0; i<keypoints_curr_.size(); i++ )
    {
        double d = ref_->findDepth(keypoints_curr_[i]);
        if ( d > 0)
        {
            Vector3d p_cam = ref_->camera_->pixel2camera(
                Vector2d(keypoints_curr_[i].pt.x, keypoints_curr_[i].pt.y), d
            );
            pts_3d_ref_.push_back( cv::Point3f( p_cam(0,0), p_cam(1,0), p_cam(2,0) ));
            descriptors_ref_.push_back(descriptors_curr_.row(i));
        }
    }
}

void VisualOdometry::poseEstimationPnP()
{
    vector<cv::Point3f> pts3d;
    vector<cv::Point2f> pts2d;

    for ( cv::DMatch m:feature_matches_ )
    {
        pts3d.push_back( pts_3d_ref_[m.queryIdx] );
        pts2d.push_back( keypoints_curr_[m.trainIdx].pt );
    }

    Mat K = ( cv::Mat_<double>(3,3)<<
        ref_->camera_->fx_, 0, ref_->camera_->cx_,
        0, ref_->camera_->fy_, ref_->camera_->cy_,
        0,0,1
    );
    Mat rvec, tvec, inliers;
    cv::solvePnPRansac( pts3d, pts2d, K, Mat(), rvec, tvec, false, 100, 4.0, 0.99, inliers );
    num_inliers_ = inliers.rows;
    cout<<"pnp inliers: "<<num_inliers_<<endl;
    T_c_r_estimated_ = SE3d(
        SO3d::exp(Vector3d(rvec.at<double>(0,0), rvec.at<double>(1,0), rvec.at<double>(2,0))),
        Vector3d(tvec.at<double>(0,0), tvec.at<double>(1,0), tvec.at<double>(2,0))
    );
}

bool VisualOdometry::checkEstimatedPose()
{
    if ( num_inliers_ < min_inliers_ )
    {
        cout<<"reject because inlier is too small: "<<num_inliers_<<endl;
        return false;
    }
    Sophus::Vector6d d = T_c_r_estimated_.log();
    if ( d.norm() > 5.0 )
    {
        cout<<"reject because motion is too large: "<<d.norm()<<endl;
        return false;
    }
    return true;
}
bool VisualOdometry::checkKeyFrame()
{
    if (ref_keyframe_ == nullptr) return true;  // 首个关键帧无条件插入

    // 计算 curr_ 相对于 ref_keyframe_ 的运动
    SE3d T_kf_curr = ref_keyframe_->T_c_w_.inverse() * curr_->T_c_w_;
    Sophus::Vector6d d = T_kf_curr.log();
    Vector3d trans = d.head<3>();
    Vector3d rot = d.tail<3>();

    if (rot.norm() > key_frame_min_rot || trans.norm() > key_frame_min_trans)
        return true;
    return false;
}

// bool VisualOdometry::checkKeyFrame()
// {
//     Sophus::Vector6d d = T_c_r_estimated_.log();
//     Vector3d trans = d.head<3>();
//     Vector3d rot = d.tail<3>();
//     if ( rot.norm() > key_frame_min_rot || trans.norm() > key_frame_min_trans )
//         return true;
//     return false;
// }

// ══════════════════════════════════════════════
// ★★★  后端优化：以下全部为新增  ★★★
// ══════════════════════════════════════════════

// ★ matchMapPoints：当前帧 ORB 特征 ↔ 全局地图点描述子匹配
void VisualOdometry::matchMapPoints()
{
    matched_query_idx_.clear();
    map_point_matches_.clear();

    if (map_->map_points_.empty()) return;

    // 收集地图点描述子
    // vector<cv::Mat> mp_descs;
    // vector<unsigned long> mp_ids;
    // for (auto& [id, mp] : map_->map_points_)
    // {
    //     if (!mp->descriptor_.empty())
    //     {
    //         mp_descs.push_back(mp->descriptor_);
    //         mp_ids.push_back(id);
    //     }
    // }
    // if (mp_descs.empty()) return;

    // cv::BFMatcher matcher(cv::NORM_HAMMING);
    // vector<vector<cv::DMatch>> knn_matches;
    // matcher.knnMatch(descriptors_curr_, mp_descs, knn_matches, 2);

 // 收集地图点描述子 → 压成单个 cv::Mat（BFMatcher 不接受 vector<Mat>）
    cv::Mat mp_descs;
    vector<unsigned long> mp_ids;
    for (auto& [id, mp] : map_->map_points_)
    {
        if (!mp->descriptor_.empty())
        {
            mp_descs.push_back(mp->descriptor_);  // 每行一个 ORB 描述子 (1x32)
            mp_ids.push_back(id);
        }
    }
    if (mp_ids.empty()) return;

    cv::BFMatcher matcher(cv::NORM_HAMMING);
    vector<vector<cv::DMatch>> knn_matches;
    matcher.knnMatch(descriptors_curr_, mp_descs, knn_matches, 2);

    // Ratio test
    for (size_t i = 0; i < knn_matches.size(); i++)
    {
        if (knn_matches[i].size() < 2) continue;
        const auto& m0 = knn_matches[i][0];
        const auto& m1 = knn_matches[i][1];
        if (m0.distance < 0.6f * m1.distance)
        {
            int kp_idx          = m0.queryIdx;
            unsigned long mp_id = mp_ids[m0.trainIdx];
            Vector2d pixel(keypoints_curr_[kp_idx].pt.x,
                            keypoints_curr_[kp_idx].pt.y);

            matched_query_idx_.insert(kp_idx);
            map_point_matches_[mp_id] = pixel;

            // // ★ 关键修复：记录观测到该地图点
            // MapPoint::Ptr mp = map_->map_points_[mp_id];
            // Observation obs;
            // obs.frame_id = curr_->id_;
            // obs.pixel    = pixel;
            // // 用深度图修正 pos_cam
            // double d = curr_->findDepth(keypoints_curr_[kp_idx]);
            // if (d > 0)
            //     obs.pos_cam = curr_->camera_->pixel2camera(pixel, d);
            // else
            //     obs.pos_cam = curr_->camera_->world2camera(mp->pos_, curr_->T_c_w_);
            // mp->observations_.push_back(obs);
            // mp->observed_times_++;
        }
    }
    cout << "map-point matches: " << map_point_matches_.size() << endl;
}

// ★ createMapPoints：从关键帧深度图创建新地图点（跳过已匹配到地图点的特征）
void VisualOdometry::createMapPoints()
{
    int created = 0;
    for (size_t i = 0; i < keypoints_curr_.size(); i++)
    {
        // 已匹配到全局地图点的特征不创建重复点
        if (matched_query_idx_.count(i)) continue;

        double d = curr_->findDepth(keypoints_curr_[i]);
        if (d <= 0) continue;

        Vector2d pixel(keypoints_curr_[i].pt.x, keypoints_curr_[i].pt.y);
        Vector3d p_world = curr_->camera_->pixel2world(pixel, curr_->T_c_w_, d);

        MapPoint::Ptr mp = MapPoint::createMapPoint();
        mp->pos_        = p_world;
        mp->norm_       = Vector3d(0, 0, 1);
        mp->descriptor_ = descriptors_curr_.row(i).clone();

        Observation obs;
        obs.frame_id = curr_->id_;
        // obs.pos_cam  = curr_->camera_->world2camera(p_world, curr_->T_c_w_);
        // 改为:
        obs.pos_cam = curr_->camera_->pixel2camera(pixel, d);
        obs.pixel    = pixel;
        mp->observations_.push_back(obs);
        mp->observed_times_ = 1;

        map_->insertMapPoint(mp);
        created++;
    }
    cout << "Created " << created << " new map points (total: "
            << map_->map_points_.size() << ")" << endl;
}

// ★ localBA：局部 Bundle Adjustment
void VisualOdometry::localBA()
{
    if (map_->keyframes_.size() < 3) return;

    // ── 1. 选取局部窗口：最近 N 个关键帧 ──
    vector<pair<unsigned long, Frame::Ptr>> kfs_sorted(
        map_->keyframes_.begin(), map_->keyframes_.end());
    sort(kfs_sorted.begin(), kfs_sorted.end(),
            [](auto& a, auto& b) { return a.first < b.first; });

    int window = min(local_ba_window_size_, (int)kfs_sorted.size());
    auto first = kfs_sorted.end() - window;

    set<unsigned long> local_kf_ids;
    map<unsigned long, Frame::Ptr> local_kfs;
    for (auto it = first; it != kfs_sorted.end(); ++it)
    {
        local_kf_ids.insert(it->first);
        local_kfs[it->first] = it->second;
    }

    // 收集被局部窗口关键帧观测到的地图点 —— 替换原来的 break 逻辑
    set<unsigned long> local_mp_ids;
    for (auto& [id, mp] : map_->map_points_)
    {
        int count_in_window = 0;
        for (auto& obs : mp->observations_)
        {
            if (local_kf_ids.count(obs.frame_id))
                count_in_window++;
        }
        if (count_in_window >= 2)
            local_mp_ids.insert(id);
    }

    // if (local_mp_ids.empty()) return;

    cout << "Local BA: " << window << " KFs, "
            << local_mp_ids.size() << " MPs (≥2 obs)" << endl;
    if (local_mp_ids.size() < 10) return;  // ★ 少于 10 个有意义的约束就不跑 BA

    // ── 2. 构建 g2o 优化器 ──
    typedef g2o::BlockSolver<g2o::BlockSolverTraits<6, 3>> BlockSolverType;
    typedef g2o::LinearSolverDense<BlockSolverType::PoseMatrixType> LinearSolverType;

    auto linearSolver = std::make_unique<LinearSolverType>();
    auto blockSolver  = std::make_unique<BlockSolverType>(std::move(linearSolver));
    g2o::OptimizationAlgorithmLevenberg* algo =
        new g2o::OptimizationAlgorithmLevenberg(std::move(blockSolver));

    g2o::SparseOptimizer optimizer;
    optimizer.setAlgorithm(algo);
    optimizer.setVerbose(false);

    // ── 3. 添加位姿顶点 ──
    map<unsigned long, int> kf_id_to_vid;
    int vid = 0;
    bool first_kf = true;
    for (auto& [kf_id, kf] : local_kfs)
    {
        g2o::VertexSE3Expmap* v = new g2o::VertexSE3Expmap();
        v->setId(vid);
        v->setEstimate(g2o::SE3Quat(
            kf->T_c_w_.rotationMatrix(),
            kf->T_c_w_.translation()));
        if (first_kf) v->setFixed(true);   // 固定首帧消除 gauge freedom
        optimizer.addVertex(v);
        kf_id_to_vid[kf_id] = vid;
        vid++;
        first_kf = false;
    }

    // ── 4. 添加地图点顶点 ──
    map<unsigned long, int> mp_id_to_vid;
    for (unsigned long mp_id : local_mp_ids)
    {
        MapPoint::Ptr mp = map_->map_points_[mp_id];
        g2o::VertexPointXYZ* v = new g2o::VertexPointXYZ();
        v->setId(vid);
        v->setEstimate(mp->pos_);
        v->setMarginalized(true);
        optimizer.addVertex(v);
        mp_id_to_vid[mp_id] = vid;
        vid++;
    }

    // ── 5. 添加重投影误差边 ──
// ── 5. 添加 2D 重投影误差边（EdgeProjectXYZ2UV）──
    Camera* cam = curr_->camera_.get();
    int edge_count = 0;
    for (unsigned long mp_id : local_mp_ids)
    {
        MapPoint::Ptr mp = map_->map_points_[mp_id];
        for (auto& obs : mp->observations_)
        {
            if (!local_kf_ids.count(obs.frame_id)) continue;

            EdgeProjectXYZRGBD* edge = new EdgeProjectXYZRGBD();
            edge->setId(edge_count++);
            edge->setVertex(0, optimizer.vertex(mp_id_to_vid[mp_id]));
            edge->setVertex(1, optimizer.vertex(kf_id_to_vid[obs.frame_id]));
            edge->setMeasurement(obs.pos_cam);               // 3D 测量（深度传感器实测）
            edge->setInformation(Eigen::Matrix3d::Identity() * 10.0);

            g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber();
            rk->setDelta(0.2);                                // 20cm outlier 阈值
            edge->setRobustKernel(rk);

            optimizer.addEdge(edge);
        }
    }
    cout << "  BA edges (3D): " << edge_count << endl;




    // Camera* cam = curr_->camera_.get();
    // int edge_count = 0;
    // for (unsigned long mp_id : local_mp_ids)
    // {
    //     MapPoint::Ptr mp = map_->map_points_[mp_id];
    //     for (auto& obs : mp->observations_)
    //     {
    //         if (!local_kf_ids.count(obs.frame_id)) continue;

    //         EdgeProjectXYZ2UV* edge = new EdgeProjectXYZ2UV();
    //         edge->setId(edge_count++);
    //         edge->setVertex(0, optimizer.vertex(mp_id_to_vid[mp_id]));
    //         edge->setVertex(1, optimizer.vertex(kf_id_to_vid[obs.frame_id]));
    //         edge->setMeasurement(obs.pixel);
    //         edge->setInformation(Eigen::Matrix2d::Identity());
    //         edge->camera_ = cam;

    //         // Huber 核抑制 outlier
    //         g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber();
    //         rk->setDelta(sqrt(5.991));
    //         edge->setRobustKernel(rk);

    //         optimizer.addEdge(edge);
    //     }
    // }
    // cout << "  BA edges: " << edge_count << endl;

    // ── 6. 优化 ──
    optimizer.initializeOptimization();
    optimizer.optimize(10);

    // ── 7. 回写优化结果 ──
    for (auto& [kf_id, vid] : kf_id_to_vid)
    {
        g2o::VertexSE3Expmap* v =
            static_cast<g2o::VertexSE3Expmap*>(optimizer.vertex(vid));
        g2o::SE3Quat est = v->estimate();
        local_kfs[kf_id]->T_c_w_ = SE3d(
            est.rotation().toRotationMatrix(),
            est.translation());
    }
    for (auto& [mp_id, vid] : mp_id_to_vid)
    {
        g2o::VertexPointXYZ* v =
            static_cast<g2o::VertexPointXYZ*>(optimizer.vertex(vid));
        map_->map_points_[mp_id]->pos_ = v->estimate();
    }

    cout << "  Local BA done." << endl;
}

void VisualOdometry::addKeyFrame()
    {
        cout << "adding a key-frame" << endl;
        map_->insertKeyFrame(curr_);
    
        // ★ 投影法：遍历已有地图点，投影到当前关键帧
        struct ObsCandidate { unsigned long mp_id; Vector2d pixel; double err; };
        vector<ObsCandidate> cands;
        cands.reserve(200);
    
        Camera* cam = curr_->camera_.get();
        for (auto& [mp_id, mp] : map_->map_points_)
        {
            Vector3d p_cam = cam->world2camera(mp->pos_, curr_->T_c_w_);
            if (p_cam.z() <= 0.2) continue;
    
            Vector2d px = cam->camera2pixel(p_cam);
            if (px.x() < 1 || px.x() >= curr_->color_.cols - 1 ||
                px.y() < 1 || px.y() >= curr_->color_.rows - 1)
                continue;
    
            cv::KeyPoint kp(px.x(), px.y(), 1);
            double d = curr_->findDepth(kp);
            if (d <= 0) continue;
    
            double dz = std::fabs(d - p_cam.z());
            if (dz > 0.08 && dz > 0.10 * p_cam.z()) continue;  // ★ 3cm 绝对 + 5% 相对
    
            cands.push_back({mp_id, px, dz});
        }
    
        // 按深度误差升序，最多保留 100 个
        std::sort(cands.begin(), cands.end(),
                  [](const ObsCandidate& a, const ObsCandidate& b) { return a.err < b.err; });
        int n = std::min(100, (int)cands.size());
    
        for (int i = 0; i < n; i++)
        {
            auto& c = cands[i];
            MapPoint::Ptr mp = map_->map_points_[c.mp_id];

            cv::KeyPoint kp(c.pixel.x(), c.pixel.y(), 1);
            double d = curr_->findDepth(kp);

            Observation obs;
            obs.frame_id = curr_->id_;
            obs.pixel    = c.pixel;
            obs.pos_cam  = cam->pixel2camera(c.pixel, d);
            mp->observations_.push_back(obs);
            mp->observed_times_++;
        }
        cout << "  projection obs: " << n << "/" << cands.size() << endl;
    
        createMapPoints();
        localBA();
    }

// void VisualOdometry::addKeyFrame()
//     {
//         cout << "adding a key-frame" << endl;
//         map_->insertKeyFrame(curr_);
    
//         // ★ 收集通过几何校验的观测候选
//         struct ObsCandidate {
//             unsigned long mp_id;
//             Vector2d      pixel;
//             float         ratio;
//         };
//         vector<ObsCandidate> candidates;
//         candidates.reserve(map_point_matches_.size());
    
//         for (auto& [mp_id, pixel] : map_point_matches_)
//         {
//             MapPoint::Ptr mp = map_->map_points_[mp_id];
//             Vector2d proj = curr_->camera_->world2pixel(mp->pos_, curr_->T_c_w_);
//             double err = (proj - pixel).norm();
//             if (err > 3.0) continue;
    
//             ObsCandidate c;
//             c.mp_id = mp_id;
//             c.pixel = pixel;
//             c.ratio = (float)err;
//             candidates.push_back(c);
//         }
    
//         // ★ 按重投影误差升序，只保留前 100 个
//         std::sort(candidates.begin(), candidates.end(),
//                   [](const ObsCandidate& a, const ObsCandidate& b) -> bool {
//                       return a.ratio < b.ratio;
//                   });
//         int max_obs = std::min(100, (int)candidates.size());
//         cout << "  cross-KF obs candidates: " << candidates.size()
//              << ", kept: " << max_obs << endl;
    
//         for (int i = 0; i < max_obs; i++)
//         {
//             auto& c = candidates[i];
//             MapPoint::Ptr mp = map_->map_points_[c.mp_id];
    
//             Observation obs;
//             obs.frame_id = curr_->id_;
//             obs.pixel    = c.pixel;
//             double d = -1;
//             for (size_t ki = 0; ki < keypoints_curr_.size(); ki++)
//             {
//                 if (fabs(keypoints_curr_[ki].pt.x - c.pixel.x()) < 0.5 &&
//                     fabs(keypoints_curr_[ki].pt.y - c.pixel.y()) < 0.5)
//                 {
//                     d = curr_->findDepth(keypoints_curr_[ki]);
//                     break;
//                 }
//             }
//             if (d > 0)
//                 obs.pos_cam = curr_->camera_->pixel2camera(c.pixel, d);
//             else
//                 obs.pos_cam = curr_->camera_->world2camera(mp->pos_, curr_->T_c_w_);
    
//             mp->observations_.push_back(obs);
//             mp->observed_times_++;
//         }
    
//         createMapPoints();
//         localBA();
//     }
}
