#include "myslam/g2o_types.h"

namespace myslam
{
void EdgeProjectXYZRGBD::computeError()
{
    // const g2o::VertexPointXYZ* point = static_cast<const g2o::VertexPointXYZ*> ( _vertices[0] );
    const g2o::VertexPointXYZ* point =static_cast<g2o::VertexPointXYZ*>(_vertices[0]);

    const g2o::VertexSE3Expmap* pose = static_cast<const g2o::VertexSE3Expmap*> ( _vertices[1] );
    _error = _measurement - pose->estimate().map ( point->estimate() );
}

void EdgeProjectXYZRGBD::linearizeOplus()
{
    g2o::VertexSE3Expmap* pose = static_cast<g2o::VertexSE3Expmap *> ( _vertices[1] );
    g2o::SE3Quat T ( pose->estimate() );
    g2o::VertexPointXYZ* point = static_cast<g2o::VertexPointXYZ*> ( _vertices[0] );
    Eigen::Vector3d xyz = point->estimate();
    Eigen::Vector3d xyz_trans = T.map ( xyz );
    double x = xyz_trans[0];
    double y = xyz_trans[1];
    double z = xyz_trans[2];

    _jacobianOplusXi = - T.rotation().toRotationMatrix();

    _jacobianOplusXj ( 0,0 ) = 0;
    _jacobianOplusXj ( 0,1 ) = -z;
    _jacobianOplusXj ( 0,2 ) = y;
    _jacobianOplusXj ( 0,3 ) = -1;
    _jacobianOplusXj ( 0,4 ) = 0;
    _jacobianOplusXj ( 0,5 ) = 0;

    _jacobianOplusXj ( 1,0 ) = z;
    _jacobianOplusXj ( 1,1 ) = 0;
    _jacobianOplusXj ( 1,2 ) = -x;
    _jacobianOplusXj ( 1,3 ) = 0;
    _jacobianOplusXj ( 1,4 ) = -1;
    _jacobianOplusXj ( 1,5 ) = 0;

    _jacobianOplusXj ( 2,0 ) = -y;
    _jacobianOplusXj ( 2,1 ) = x;
    _jacobianOplusXj ( 2,2 ) = 0;
    _jacobianOplusXj ( 2,3 ) = 0;
    _jacobianOplusXj ( 2,4 ) = 0;
    _jacobianOplusXj ( 2,5 ) = -1;
}

void EdgeProjectXYZRGBDPoseOnly::computeError()
{
    const g2o::VertexSE3Expmap* pose = static_cast<const g2o::VertexSE3Expmap*> ( _vertices[0] );
    _error = _measurement - pose->estimate().map ( point_ );
}

void EdgeProjectXYZRGBDPoseOnly::linearizeOplus()
{
    g2o::VertexSE3Expmap* pose = static_cast<g2o::VertexSE3Expmap*> ( _vertices[0] );
    g2o::SE3Quat T ( pose->estimate() );
    Vector3d xyz_trans = T.map ( point_ );
    double x = xyz_trans[0];
    double y = xyz_trans[1];
    double z = xyz_trans[2];

    _jacobianOplusXi ( 0,0 ) = 0;
    _jacobianOplusXi ( 0,1 ) = -z;
    _jacobianOplusXi ( 0,2 ) = y;
    _jacobianOplusXi ( 0,3 ) = -1;
    _jacobianOplusXi ( 0,4 ) = 0;
    _jacobianOplusXi ( 0,5 ) = 0;

    _jacobianOplusXi ( 1,0 ) = z;
    _jacobianOplusXi ( 1,1 ) = 0;
    _jacobianOplusXi ( 1,2 ) = -x;
    _jacobianOplusXi ( 1,3 ) = 0;
    _jacobianOplusXi ( 1,4 ) = -1;
    _jacobianOplusXi ( 1,5 ) = 0;

    _jacobianOplusXi ( 2,0 ) = -y;
    _jacobianOplusXi ( 2,1 ) = x;
    _jacobianOplusXi ( 2,2 ) = 0;
    _jacobianOplusXi ( 2,3 ) = 0;
    _jacobianOplusXi ( 2,4 ) = 0;
    _jacobianOplusXi ( 2,5 ) = -1;
}

void EdgeProjectXYZ2UVPoseOnly::computeError()
{
    const g2o::VertexSE3Expmap* pose = static_cast<const g2o::VertexSE3Expmap*> ( _vertices[0] );
    _error = _measurement - camera_->camera2pixel ( 
        pose->estimate().map(point_) );
}

void EdgeProjectXYZ2UVPoseOnly::linearizeOplus()
{
    g2o::VertexSE3Expmap* pose = static_cast<g2o::VertexSE3Expmap*> ( _vertices[0] );
    g2o::SE3Quat T ( pose->estimate() );
    Vector3d xyz_trans = T.map ( point_ );
    double x = xyz_trans[0];
    double y = xyz_trans[1];
    double z = xyz_trans[2];
    double z_2 = z*z;

    _jacobianOplusXi ( 0,0 ) =  x*y/z_2 *camera_->fx_;
    _jacobianOplusXi ( 0,1 ) = - ( 1+ ( x*x/z_2 ) ) *camera_->fx_;
    _jacobianOplusXi ( 0,2 ) = y/z * camera_->fx_;
    _jacobianOplusXi ( 0,3 ) = -1./z * camera_->fx_;
    _jacobianOplusXi ( 0,4 ) = 0;
    _jacobianOplusXi ( 0,5 ) = x/z_2 * camera_->fx_;

    _jacobianOplusXi ( 1,0 ) = ( 1+y*y/z_2 ) *camera_->fy_;
    _jacobianOplusXi ( 1,1 ) = -x*y/z_2 *camera_->fy_;
    _jacobianOplusXi ( 1,2 ) = -x/z *camera_->fy_;
    _jacobianOplusXi ( 1,3 ) = 0;
    _jacobianOplusXi ( 1,4 ) = -1./z *camera_->fy_;
    _jacobianOplusXi ( 1,5 ) = y/z_2 *camera_->fy_;
}
void EdgeProjectXYZ2UV::computeError()
    {
        const g2o::VertexPointXYZ*   point = static_cast<const g2o::VertexPointXYZ*>(_vertices[0]);
        const g2o::VertexSE3Expmap*  pose  = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
        _error = _measurement - camera_->camera2pixel(pose->estimate().map(point->estimate()));
    }
    
void EdgeProjectXYZ2UV::linearizeOplus()
    {
        g2o::VertexPointXYZ*  point_v = static_cast<g2o::VertexPointXYZ*>(_vertices[0]);
        g2o::VertexSE3Expmap* pose_v  = static_cast<g2o::VertexSE3Expmap*>(_vertices[1]);
    
        g2o::SE3Quat T(pose_v->estimate());
        Vector3d p_world = point_v->estimate();
        Vector3d p_cam   = T.map(p_world);
    
        double x = p_cam[0], y = p_cam[1], z = p_cam[2];
        double z2 = z * z, invz = 1.0 / z, invz2 = 1.0 / z2;
        double fx = camera_->fx_, fy = camera_->fy_;
    
        // ── Jacobian w.r.t. point (2×3) ──
        // ∂e/∂p_world = ∂e/∂p_cam · R
        Eigen::Matrix<double, 2, 3> de_dpc;
        de_dpc << -fx * invz,    0,          fx * x * invz2,
                      0,        -fy * invz,  fy * y * invz2;
        _jacobianOplusXi = de_dpc * T.rotation().toRotationMatrix();
    
        // ── Jacobian w.r.t. pose (2×6, [ω; υ] 顺序) ──
        // ∂e/∂δξ = de_dpc · [-[p_cam]× | I₃]
    
        // rotation part (col 0-2)
        _jacobianOplusXj(0,0) =  x * y * invz2 * fx;
        _jacobianOplusXj(0,1) = -(1 + x * x * invz2) * fx;
        _jacobianOplusXj(0,2) =  y * invz * fx;
        _jacobianOplusXj(1,0) = (1 + y * y * invz2) * fy;
        _jacobianOplusXj(1,1) = -x * y * invz2 * fy;
        _jacobianOplusXj(1,2) = -x * invz * fy;
    
        // translation part (col 3-5)
        _jacobianOplusXj(0,3) = -fx * invz;
        _jacobianOplusXj(0,4) =  0;
        _jacobianOplusXj(0,5) =  fx * x * invz2;
        _jacobianOplusXj(1,3) =  0;
        _jacobianOplusXj(1,4) = -fy * invz;
        _jacobianOplusXj(1,5) =  fy * y * invz2;
    }

}