#include <fstream>
#include <iomanip>
#include <chrono>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <pangolin/pangolin.h>

#include "myslam/config.h"
#include "myslam/visual_odometry.h"

int main ( int argc, char** argv )
{
    if ( argc < 2 )
    {
        cout<<"usage: run_vo parameter_file [output_trajectory.txt]"<<endl;
        return 1;
    }

    myslam::Config::setParameterFile ( argv[1] );
    myslam::VisualOdometry::Ptr vo ( new myslam::VisualOdometry );

    string dataset_dir = myslam::Config::get<string> ( "dataset_dir" );
    cout<<"dataset: "<<dataset_dir<<endl;
    ifstream fin ( dataset_dir+"/associate.txt" );
    if ( !fin )
    {
        cout<<"please generate the associate file called associate.txt!"<<endl;
        return 1;
    }

    vector<string> rgb_files, depth_files;
    vector<double> rgb_times, depth_times;
    while ( !fin.eof() )
    {
        string rgb_time, rgb_file, depth_time, depth_file;
        fin>>rgb_time>>rgb_file>>depth_time>>depth_file;
        rgb_times.push_back ( atof ( rgb_time.c_str() ) );
        depth_times.push_back ( atof ( depth_time.c_str() ) );
        rgb_files.push_back ( dataset_dir+"/"+rgb_file );
        depth_files.push_back ( dataset_dir+"/"+depth_file );

        if ( fin.good() == false )
            break;
    }

    myslam::Camera::Ptr camera ( new myslam::Camera );
        // 从配置文件加载相机内参
    camera->fx_ = myslam::Config::get<float>("camera.fx");
    camera->fy_ = myslam::Config::get<float>("camera.fy");
    camera->cx_ = myslam::Config::get<float>("camera.cx");
    camera->cy_ = myslam::Config::get<float>("camera.cy");
    camera->depth_scale_ = myslam::Config::get<float>("camera.depth_scale");
    // ---------- Pangolin 3D visualization ----------
    pangolin::CreateWindowAndBind("Visual Odometry", 1024, 768);
    glEnable(GL_DEPTH_TEST);

    pangolin::OpenGlRenderState s_cam(
        pangolin::ProjectionMatrix(1024, 768, 500, 500, 512, 389, 0.1, 1000),
        pangolin::ModelViewLookAt(0, -3, -6, 0, 0, 0, pangolin::AxisY)
    );

    pangolin::View& d_cam = pangolin::CreateDisplay()
        .SetBounds(0.0, 1.0, 0.0, 1.0, -1024.0f/768.0f)
        .SetHandler(new pangolin::Handler3D(s_cam));

    vector<Vector3d> traj;                              // 可视化用（平移）
    vector<pair<double, Sophus::SE3d>> recorded_poses;  // 保存用（时间戳 + 完整位姿）

    // 输出轨迹文件路径
    string output_path = string(argv[0]).substr(0, string(argv[0]).rfind("/bin/")) + "/results/vo_trajectory.txt";
    if (argc >= 3) {
        output_path = argv[2];
    }

    cout<<"read total "<<rgb_files.size() <<" entries"<<endl;
    for ( int i=0; i<rgb_files.size(); i++ )
    {
        Mat color = cv::imread ( rgb_files[i] );
        Mat depth = cv::imread ( depth_files[i], -1 );
        if ( color.data==nullptr || depth.data==nullptr )
            break;

        myslam::Frame::Ptr pFrame = myslam::Frame::createFrame();
        pFrame->camera_ = camera;
        pFrame->color_ = color;
        pFrame->depth_ = depth;
        pFrame->time_stamp_ = rgb_times[i];

        // 计时（std::chrono 替代 boost::timer）
        auto t1 = chrono::steady_clock::now();
        vo->addFrame ( pFrame );
        auto t2 = chrono::steady_clock::now();
        cout<<"VO costs time: "<<chrono::duration<double>(t2-t1).count()<<endl;
        
        if ( vo->state_ == myslam::VisualOdometry::LOST )
            break;

        SE3d Tcw = pFrame->T_c_w_.inverse();   // 相机在世界中的位姿
        traj.push_back(Tcw.translation());
        recorded_poses.emplace_back(rgb_times[i], Tcw);  // 保存完整位姿

        // ---------- 3D 渲染 ----------
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        d_cam.Activate(s_cam);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);

        // 世界坐标系
        pangolin::glDrawAxis(1.0);

        // 轨迹（蓝色）
        glColor3f(0.0f, 0.0f, 1.0f);
        glLineWidth(4.0f);
        glBegin(GL_LINE_STRIP);
        for (auto& p : traj)
            glVertex3d(p(0), p(1), p(2));
        glEnd();

        // 当前相机位姿（绿色小轴）
        glPushMatrix();
        glMultMatrixd(Tcw.matrix().data());
        glColor3f(0.0f, 1.0f, 0.0f);
        pangolin::glDrawAxis(0.3);
        glPopMatrix();

        // 2D 图像
        cv::imshow("image", color);
        cv::waitKey(1);

        pangolin::FinishFrame();
        if (pangolin::ShouldQuit())
            break;
    }

    // // 保存轨迹为 TUM 格式（evo 可直接读取）
    // cout<<"Saving trajectory to "<<output_path<<" ..."<<endl;
    // ofstream fout(output_path);
    // fout << "# timestamp tx ty tz qx qy qz qw\n";
    // fout << fixed << setprecision(6);
    // for (auto& [ts, Tcw] : recorded_poses) {
    //     auto t = Tcw.translation();
    //     auto q = Tcw.unit_quaternion();
    //     fout << ts << " "
    //          << t.x() << " " << t.y() << " " << t.z() << " "
    //          << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
    // }
    // fout.close();
    // cout<<"Trajectory saved: "<<output_path<<" ("<<recorded_poses.size()<<" poses)"<<endl;

    // cout<<"VO finished. Close the Pangolin window or press any key to exit."<<endl;


    // ── 输出 1：全量 792 帧轨迹（逐帧，含 BA 实时优化效果）──
    ofstream fout(output_path);
    fout << "# timestamp tx ty tz qx qy qz qw\n";
    fout << fixed << setprecision(6);
    for (auto& [ts, Tcw] : recorded_poses) {
        auto t = Tcw.translation();
        auto q = Tcw.unit_quaternion();
        fout << ts << " "
                << t.x() << " " << t.y() << " " << t.z() << " "
                << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
    }
    fout.close();
    cout << "Full trajectory saved: " << output_path
            << " (" << recorded_poses.size() << " poses)" << endl;

    // ── 输出 2：纯关键帧优化轨迹 ──
    string kf_path = output_path.substr(0, output_path.find_last_of('.')) + "_kf.txt";
    ofstream fkf(kf_path);
    fkf << "# timestamp tx ty tz qx qy qz qw\n";
    fkf << fixed << setprecision(6);

    using KFPair = pair<unsigned long, myslam::Frame::Ptr>;
    vector<KFPair> kfs(vo->map_->keyframes_.begin(), vo->map_->keyframes_.end());
    sort(kfs.begin(), kfs.end(),
            [](const KFPair& a, const KFPair& b) { return a.first < b.first; });

    for (auto& [id, kf] : kfs) {
        SE3d Twc = kf->T_c_w_;
        SE3d Tcw = Twc.inverse();
        auto t = Tcw.translation();
        auto q = Tcw.unit_quaternion();
        fkf << kf->time_stamp_ << " "
            << t.x() << " " << t.y() << " " << t.z() << " "
            << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
    }
    fkf.close();
    cout << "Optimized KF trajectory saved: " << kf_path
            << " (" << kfs.size() << " keyframes)" << endl;



    
    // // 保存优化后的轨迹（从 map 中取关键帧的优化位姿）
    // cout << "Saving optimized trajectory to " << output_path << " ..." << endl;
    // ofstream fout(output_path);
    // fout << "# timestamp tx ty tz qx qy qz qw\n";
    // fout << fixed << setprecision(6);
    
    // // 按 id 排序关键帧，输出优化后的位姿
    // using KFPair = pair<unsigned long, myslam::Frame::Ptr>;
    // vector<KFPair> kfs(vo->map_->keyframes_.begin(), vo->map_->keyframes_.end());
    // sort(kfs.begin(), kfs.end(),
    //      [](const KFPair& a, const KFPair& b) { return a.first < b.first; });
    
    // for (auto& [id, kf] : kfs) {
    //     SE3d Twc = kf->T_c_w_;
    //     SE3d Tcw = Twc.inverse();
    //     auto t = Tcw.translation();
    //     auto q = Tcw.unit_quaternion();
    //     fout << kf->time_stamp_ << " "
    //          << t.x() << " " << t.y() << " " << t.z() << " "
    //          << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
    // }
    // fout.close();
    // cout << "Optimized trajectory saved: " << kfs.size() << " keyframe poses." << endl;





    cv::waitKey(0);
    return 0;
}