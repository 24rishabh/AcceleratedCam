package com.accel.cam.ui

import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import com.accel.cam.databinding.ActivityMainBinding

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        // TODO: add camera permission request
        // TODO: wire up ViewModel
        // TODO: connect dashboard
    }
}