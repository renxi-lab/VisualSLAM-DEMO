#ifndef MYSLAM_G2O_TYPES_H
#define MYSLAM_G2O_TYPES_H

#include "myslam/common_include.h"
#include "myslam/camera.h"
#include <g2o/types/slam3d/vertex_pointxyz.h>

#include <g2o/core/base_vertex.h>
#include <g2o/core/base_binary_edge.h>
#include <g2o/core/base_unary_edge.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/optimization_algorithm_levenberg.h>
#include <g2o/types/sba/types_six_dof_expmap.h>
#include <g2o/solvers/dense/linear_solver_dense.h>
#include <g2o/core/robust_kernel.h>
#include <g2o/core/robust_kernel_impl.h>

namespace myslam
{

// 3D-3D 误差边：位姿 + 地图点 联合优化
class EdgeProjectXYZRGBD : public g2o::BaseBinaryEdge<3, Eigen::Vector3d,
                                g2o::VertexPointXYZ, g2o::VertexSE3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    virtual void computeError();
    virtual void linearizeOplus();
    virtual bool read(std::istream& in) { return false; }
    virtual bool write(std::ostream& out) const { return false; }
};

// 3D-3D 误差边：只优化位姿
class EdgeProjectXYZRGBDPoseOnly : public g2o::BaseUnaryEdge<3, Eigen::Vector3d,
                                        g2o::VertexSE3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    virtual void computeError();
    virtual void linearizeOplus();
    virtual bool read(std::istream& in) { return false; }
    virtual bool write(std::ostream& out) const { return false; }
    Vector3d point_;
};

// 重投影误差边：只优化位姿（PnP 精修用）
class EdgeProjectXYZ2UVPoseOnly : public g2o::BaseUnaryEdge<2, Eigen::Vector2d,
                                        g2o::VertexSE3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    virtual void computeError();
    virtual void linearizeOplus();
    virtual bool read(std::istream& in) { return false; }
    virtual bool write(std::ostream& os) const { return false; }
    Vector3d point_;
    Camera* camera_;
};

// 重投影误差边：位姿 + 地图点 联合优化（Local BA 用）
class EdgeProjectXYZ2UV : public g2o::BaseBinaryEdge<2, Eigen::Vector2d,
                                g2o::VertexPointXYZ, g2o::VertexSE3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    virtual void computeError();
    virtual void linearizeOplus();
    virtual bool read(std::istream& in) { return false; }
    virtual bool write(std::ostream& out) const { return false; }
    Camera* camera_;
};

}

#endif // MYSLAM_G2O_TYPES_H